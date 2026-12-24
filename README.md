# Bedrock Grounding Bench

RAG answers can sound right and still say things the source never said. Amazon
Bedrock gives you two ways to catch that: the Guardrails contextual grounding
check, which returns a score, and a model acting as judge.

This project answers a practical question: **when is the guardrail score enough,
and when is it worth paying for a model call?**

It tests both on [RAGTruth](https://github.com/ParticleMedia/RAGTruth), 17,790
model answers whose hallucinated spans were marked by people. It then calibrates
a two-stage check that asks the model only when the guardrail is unsure, and
deploys that check as a Lambda function.

## Results

### Local baseline (complete, no AWS calls)

The baseline scores an answer by the share of its words found in the source. Its
threshold was chosen on 14,942 training answers. These are the 2,675 test answers.

| System | Precision | Recall | F1 (95% CI) | Accuracy |
|---|---|---|---|---|
| flag everything | 0.353 | 1.000 | 0.521 | 0.353 |
| word coverage | 0.510 | 0.846 | 0.636 (0.608 to 0.660) | 0.659 |

| F1 by task | QA | Summary | Data2txt |
|---|---|---|---|
| flag everything | 0.309 | 0.370 | 0.783 |
| word coverage | 0.416 | 0.436 | 0.784 |

The overall score hides a weakness. On Data2txt, where answers describe a
business from JSON, word coverage does no better than flagging everything.

### Bedrock

Not run yet. Add `runs/report.md` here with the date, Region and model ID.

## Reproduce the baseline

Needs Python 3.10+.

```bash
pip install -e ".[dev]" && pytest -q
git clone https://github.com/ParticleMedia/RAGTruth ragtruth
grounding-bench run lexical --ragtruth ragtruth --runs results/lexical
grounding-bench report --ragtruth ragtruth --runs results/lexical
```

## Run it on Bedrock

Bedrock calls are billed. Look up current prices for your Region and model, set
an AWS budget, and start with `--per-task 10`. Use a new `--runs`
folder if you change the guardrail or model.

```bash
sam build && sam deploy --guided       # creates the guardrail and the function

P="--input-price X --output-price Y --unit-price Z"
S="--ragtruth ragtruth --per-task 300 --runs runs"

grounding-bench plan $S $P                                  # estimate, no calls
grounding-bench run lexical $S
grounding-bench run guardrail $S $P --max-usd 5 --guardrail-id <GuardrailId>
grounding-bench run model $S $P --max-usd 5 --model-id <ModelId>
grounding-bench report $S $P
```

Runs save every verdict, so you can stop and resume. `--max-usd` stops new work
once the estimated spend reaches the limit. It can go over by one batch, and it
uses the prices you typed in. It does not replace an AWS budget.

`runs/policy.json` holds the calibrated `low` and `high`. Redeploy with those as
the `Low` and `High` parameters. Until then, the function always asks the model.

## Method

- **Positive class:** an unsupported answer, meaning reviewers marked any span.
- **No leakage:** thresholds come from the training split. No source is in both.
- **Same test for all:** systems are compared only on answers every judge scored.
  The report shows how many were dropped.
- **Intervals:** 2,000 bootstrap draws that resample whole sources, because
  several answers share each source.
- **Two-stage rule:** the fewest model calls whose calibration F1 is within 0.01
  of asking the model every time.
- **Failures:** a judge error is never counted as a pass.

## Limits

- RAGTruth is English and its answers come from 2023 models.
- Any marked span fails the whole answer, including added facts that are true but
  not in the source.
- The dataset is public, so a judge model may have seen it in training.
- Calibrate on your own data before using these thresholds in production.

## Related work

[guardrail-bench](https://github.com/ArchStreetCyber/guardrail-bench) studies
Bedrock's grounding score on a support bot, with labels from a model grader. This
project uses human labels, a held-out test split and a two-stage check.

RAGTruth is MIT licensed, copyright 2023 Particle Media. This repo stores answer
IDs and scores, not the dataset text.
