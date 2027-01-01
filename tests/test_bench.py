import json
import random

import boto3
import pytest
from botocore.exceptions import ClientError
from botocore.stub import Stubber

from grounding_bench import analysis, dataset
from grounding_bench.cli import main
from grounding_bench.handler import check_answer
from grounding_bench.judges import (
    GuardrailJudge, JudgeError, LexicalJudge, ModelJudge, Verdict,
)
from grounding_bench.report import build
from grounding_bench.runner import read_rows, run

PRICES = {"input_per_million": 0, "output_per_million": 0, "units_per_thousand": 1000}


@pytest.fixture
def bedrock():
    """Real boto3 client with stubbed replies, so request shapes are validated."""
    client = boto3.client(
        "bedrock-runtime", region_name="us-west-2",
        aws_access_key_id="test", aws_secret_access_key="test",
    )
    with Stubber(client) as stub:
        yield client, stub


def converse(text, stop="end_turn"):
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": stop,
        "usage": {"inputTokens": 50, "outputTokens": 10, "totalTokens": 60},
        "metrics": {"latencyMs": 5},
    }


def guardrail(value):
    filters = [] if value is None else [
        {"type": "GROUNDING", "threshold": 0.7, "score": value, "action": "NONE"}
    ]
    units = dict.fromkeys(
        ("topicPolicyUnits", "contentPolicyUnits", "wordPolicyUnits",
         "sensitiveInformationPolicyUnits", "sensitiveInformationPolicyFreeUnits"), 0
    )
    return {
        "usage": units | {"contextualGroundingPolicyUnits": 3},
        "action": "NONE", "outputs": [],
        "assessments": [{"contextualGroundingPolicy": {"filters": filters}}],
    }


def make_items(n, task="QA"):
    return [
        dataset.Item(str(i), f"s{i // 2}", task, "src", "q", "ans", i % 3 != 0)
        for i in range(n)
    ]


class FakeJudge:
    name, config = "fake", "v1"

    def __init__(self, fail_on=()):
        self.calls, self.fail_on = 0, set(fail_on)

    def check(self, *_):
        self.calls += 1
        if self.calls in self.fail_on:
            raise JudgeError("bad reply")
        return Verdict(True, 0.9, text_units=1)


def test_guardrail_reads_score_and_billed_units(bedrock):
    client, stub = bedrock
    stub.add_response("apply_guardrail", guardrail(0.2))
    verdict = GuardrailJudge(client, "abc", "DRAFT").check("s", "q", "a")
    assert (verdict.supported, verdict.score, verdict.text_units) == (False, 0.2, 3)


def test_guardrail_without_score_is_an_error(bedrock):
    client, stub = bedrock
    stub.add_response("apply_guardrail", guardrail(None))
    with pytest.raises(JudgeError):
        GuardrailJudge(client, "abc", "DRAFT").check("s", "q", "a")


@pytest.mark.parametrize("text,stop", [
    ("I think so", "end_turn"),
    ('{"supported": "yes"}', "end_turn"),
    ('{"supported": true}', "max_tokens"),
])
def test_model_bad_reply_is_an_error(bedrock, text, stop):
    client, stub = bedrock
    stub.add_response("converse", converse(text, stop))
    with pytest.raises(JudgeError):
        ModelJudge(client, "m").check("s", "q", "a")


def test_lexical_score():
    judge = LexicalJudge()
    assert judge.check("open until 14", "", "open until 14").score == 1.0
    assert judge.check("open until 14", "", "open until 15").score == pytest.approx(2 / 3, abs=1e-3)


def test_run_resumes_and_retries_errors(tmp_path):
    path, items = tmp_path / "r.jsonl", make_items(5)
    run(FakeJudge(fail_on={2}), items, path, workers=1)
    again = FakeJudge()
    rows, _ = run(again, items, path, workers=1)
    assert again.calls == 1
    assert all(r["predicted"] for r in rows.values())


def test_run_stops_at_budget_and_counts_earlier_spend(tmp_path):
    path, items = tmp_path / "r.jsonl", make_items(10)
    judge = FakeJudge()
    _, spent = run(judge, items, path, workers=1, prices=PRICES, max_usd=3)
    assert judge.calls == 3 and spent == 3
    run(judge, items, path, workers=1, prices=PRICES, max_usd=3)
    assert judge.calls == 3


def test_unusable_replies_count_towards_the_budget(bedrock, tmp_path):
    client, stub = bedrock
    prices = PRICES | {"input_per_million": 1e6 / 50}  # one USD per call
    path, items = tmp_path / "r.jsonl", make_items(5)
    for _ in range(3):
        stub.add_response("converse", converse("I think so"))
    _, spent = run(ModelJudge(client, "m"), items, path, 1, prices, max_usd=2)
    assert spent == 2
    _, spent = run(ModelJudge(client, "m"), items, path, 1, prices, max_usd=3)
    assert spent == 3


def test_run_refuses_to_mix_setups(tmp_path):
    path, other = tmp_path / "r.jsonl", FakeJudge()
    run(FakeJudge(), make_items(1), path)
    other.config = "v2"
    with pytest.raises(ValueError):
        run(other, make_items(2), path)


def test_access_error_stops_the_run(bedrock, tmp_path):
    client, stub = bedrock
    stub.add_client_error("converse", "AccessDeniedException")
    with pytest.raises(ClientError):
        run(ModelJudge(client, "m"), make_items(1), tmp_path / "r.jsonl")


def test_metrics_treat_unsupported_as_positive():
    c = analysis.counts([(False, False), (False, True), (True, False), (True, True)])
    assert c == (1, 1, 1, 1) and analysis.metrics(c)["f1"] == 0.5


def test_auc():
    assert analysis.auc([(True, 0.9), (False, 0.1)]) == 1.0
    assert analysis.auc([(True, 0.5), (False, 0.5)]) == 0.5
    assert analysis.auc([(True, 0.1), (False, 0.9)]) == 0.0


def test_cascade_skips_the_model_when_the_score_is_perfect():
    labels = [True, False] * 20
    scores = [0.9 if y else 0.1 for y in labels]
    low, high = analysis.calibrate_cascade(labels, scores, labels)
    assert not any(low <= s < high for s in scores)


def test_cascade_keeps_the_model_when_the_score_is_useless():
    labels = [True, False] * 20
    scores = [(i // 2) / 20 for i in range(40)]
    low, high = analysis.calibrate_cascade(labels, scores, labels)
    pairs = [(y, analysis.cascade(s, low, high, y)) for y, s in zip(labels, scores)]
    assert analysis.f1(pairs) >= 0.99


def test_report_uses_only_items_every_judge_answered():
    rng, items = random.Random(1), make_items(60)

    def rows():
        return {
            "guardrail": {
                i.id: {"predicted": True, "text_units": 1,
                       "score": min(1, max(0, rng.gauss(0.7 if i.supported else 0.4, 0.2)))}
                for i in items
            },
            "model": {i.id: {"predicted": i.supported, "input_tokens": 1} for i in items},
        }

    test = rows()
    test["model"]["0"] = {"predicted": None}
    text, policies = build(items, items, rows(), test, PRICES)
    assert "Test: 59 of 60" in text
    assert set(policies) == {"guardrail", "guardrail + model"}


@pytest.mark.parametrize("score,by,grounded", [
    (0.1, "guardrail", False), (0.95, "guardrail", True), (0.5, "model", False),
])
def test_handler_routes(bedrock, score, by, grounded):
    client, stub = bedrock
    stub.add_response("apply_guardrail", guardrail(score))
    if by == "model":
        stub.add_response("converse", converse('{"supported": false, "reason": "x"}'))
    event = {"source": "s", "query": "q", "answer": "a"}
    result = check_answer(
        GuardrailJudge(client, "abc", "DRAFT"), ModelJudge(client, "m"), event, 0.3, 0.9
    )
    assert (result["decided_by"], result["grounded"]) == (by, grounded)
    stub.assert_no_pending_responses()


def test_handler_error_is_not_a_pass(bedrock):
    client, stub = bedrock
    stub.add_response("apply_guardrail", guardrail(None))
    event = {"source": "s", "query": "q", "answer": "a"}
    result = check_answer(GuardrailJudge(client, "abc", "DRAFT"), None, event, 0.3, 0.9)
    assert result["grounded"] is None


def test_cli_end_to_end(tmp_path, capsys):
    root = tmp_path / "dataset"
    root.mkdir()
    sources, answers = [], []
    for split in ("train", "test"):
        for n in range(6):
            sid = f"{split}{n}"
            sources.append({"source_id": sid, "task_type": "Summary", "source_info": "red cat sat"})
            answers.append({
                "id": sid, "source_id": sid, "split": split, "quality": "good",
                "response": "red cat" if n % 2 else "blue dog ran", "labels": [] if n % 2 else [{}],
            })
    for name, rows in (("source_info", sources), ("response", answers)):
        (root / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)))
    common = ["--ragtruth", str(tmp_path), "--runs", str(tmp_path / "runs")]
    main(["run", "lexical", *common])
    main(["report", *common])
    assert "| lexical | 1.000 | 1.000 |" in capsys.readouterr().out
    assert len(read_rows(tmp_path / "runs" / "lexical.test.jsonl")) == 6
