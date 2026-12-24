import argparse
import json
import math
from pathlib import Path

from .dataset import load
from .judges import GuardrailJudge, LexicalJudge, ModelJudge
from .report import build
from .runner import read_rows, run

SPLITS = {"calibration": "train", "test": "test"}
JUDGES = ("lexical", "guardrail", "model")


def _prices(args):
    given = (args.input_price, args.output_price, args.unit_price)
    if all(value is None for value in given):
        return None
    if any(value is None for value in given):
        raise SystemExit("give all three prices, or none")
    return dict(
        zip(("input_per_million", "output_per_million", "units_per_thousand"), given)
    )


def _items(args):
    return {n: load(args.ragtruth, s, args.per_task) for n, s in SPLITS.items()}


def plan(args):
    """Estimate usage from text length, with no AWS calls."""
    items = [i for group in _items(args).values() for i in group]
    chars = [len(i.source) + len(i.query) + len(i.answer) for i in items]
    units = sum(math.ceil(c / 1000) for c in chars)
    tokens_in, tokens_out = sum(c / 4 + 150 for c in chars), 60 * len(items)
    print(f"{len(items)} answers per judge")
    print(f"guardrail: about {units:,} text units")
    print(f"model: about {tokens_in:,.0f} tokens in, {tokens_out:,} out (4 chars each)")
    prices = _prices(args)
    if prices:
        guardrail = units * prices["units_per_thousand"] / 1e3
        model = (
            tokens_in * prices["input_per_million"]
            + tokens_out * prices["output_per_million"]
        ) / 1e6
        print(f"estimate: USD {guardrail:.2f} guardrail, USD {model:.2f} model")


def execute(args):
    prices = _prices(args)
    if args.judge == "lexical":
        judge = LexicalJudge()
    else:
        if not prices or args.max_usd is None:
            raise SystemExit("AWS runs need all three prices and --max-usd")
        import boto3
        from botocore.config import Config

        client = boto3.client(
            "bedrock-runtime",
            region_name=args.region,
            config=Config(
                retries={"mode": "adaptive", "max_attempts": 8},
                max_pool_connections=args.workers,
            ),
        )
        if args.judge == "model":
            if not args.model_id:
                raise SystemExit("--model-id is required")
            judge = ModelJudge(client, args.model_id)
        else:
            if not args.guardrail_id:
                raise SystemExit("--guardrail-id is required")
            judge = GuardrailJudge(client, args.guardrail_id, args.guardrail_version)
    remaining = args.max_usd
    for name, items in _items(args).items():
        path = Path(args.runs) / f"{judge.name}.{name}.jsonl"
        rows, spent = run(judge, items, path, args.workers, prices, remaining)
        if remaining is not None:
            remaining = max(0.0, remaining - spent)
        done = sum(rows.get(i.id, {}).get("predicted") is not None for i in items)
        print(f"{judge.name} {name}: {done} of {len(items)} scored, USD {spent:.2f}")


def report(args):
    items, runs = _items(args), {n: {} for n in SPLITS}
    for judge in JUDGES:
        rows = {n: read_rows(Path(args.runs) / f"{judge}.{n}.jsonl") for n in SPLITS}
        if all(rows.values()):
            for name in SPLITS:
                runs[name][judge] = rows[name]
    if not runs["test"]:
        raise SystemExit("no finished runs found")
    text, policies = build(
        items["calibration"], items["test"], runs["calibration"], runs["test"],
        _prices(args),
    )
    folder = Path(args.runs)
    (folder / "report.md").write_text(text + "\n", "utf-8")
    (folder / "policy.json").write_text(json.dumps(policies, indent=2) + "\n", "utf-8")
    print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="grounding-bench")
    commands = parser.add_subparsers(required=True)
    for name, action in (("plan", plan), ("run", execute), ("report", report)):
        sub = commands.add_parser(name)
        sub.set_defaults(action=action)
        sub.add_argument("--ragtruth", required=True, help="path to a RAGTruth clone")
        sub.add_argument("--per-task", type=int, help="answers per task, per split")
        sub.add_argument("--runs", default="runs")
        sub.add_argument("--input-price", type=float, help="USD per 1M input tokens")
        sub.add_argument("--output-price", type=float, help="USD per 1M output tokens")
        sub.add_argument("--unit-price", type=float, help="USD per 1K text units")
        if name == "run":
            sub.add_argument("judge", choices=JUDGES)
            sub.add_argument("--model-id")
            sub.add_argument("--guardrail-id")
            sub.add_argument("--guardrail-version", default="DRAFT")
            sub.add_argument("--region")
            sub.add_argument("--workers", type=int, default=4)
            sub.add_argument("--max-usd", type=float)
    args = parser.parse_args(argv)
    args.action(args)


if __name__ == "__main__":
    main()
