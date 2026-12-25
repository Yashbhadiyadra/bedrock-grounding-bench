# Bedrock Grounding Bench

[![test](https://github.com/Yashbhadiyadra/bedrock-grounding-bench/actions/workflows/test.yml/badge.svg)](https://github.com/Yashbhadiyadra/bedrock-grounding-bench/actions/workflows/test.yml)

RAG answers can sound right and still say things the source never said. Amazon
Bedrock gives you two ways to catch that: the Guardrails contextual grounding
check, which returns a score, and a model acting as judge.

This project answers a practical question: **when is the guardrail score enough,
and when is it worth paying for a model call?**

It tests both on [RAGTruth](https://github.com/ParticleMedia/RAGTruth), a set of
17,790 model answers whose hallucinated spans were marked by people. It also tests
a two-stage check that asks the model only when the guardrail is unsure, and
includes a Lambda function that can run it.

**[Try the cutoff explorer](https://yashbhadiyadra.github.io/bedrock-grounding-bench/)**. See
how each threshold behaves on 900 answers, then paste your own scores to find a
cutoff and how well it is likely to hold up. It runs in your browser and uploads
nothing.

## What I found

On 900 human-labelled test answers, 35% contained something unsupported.

| System | Precision | Recall | F1 (95% CI) | USD per 1,000 |
|---|---|---|---|---|
| Flag everything | 0.352 | 1.000 | 0.521 | 0 |
| Word coverage (local) | 0.446 | 0.931 | 0.603 (0.561 to 0.642) | 0 |
| Guardrail, threshold 0.95 | 0.524 | 0.849 | 0.648 (0.604 to 0.689) | 0.37 |
| Guardrail, then model if unsure | 0.548 | 0.852 | 0.667 (0.622 to 0.707) | 0.41 |
| Nova 2 Lite on every answer | 0.839 | 0.722 | 0.776 (0.738 to 0.811) | 0.42 |

1. **A guardrail threshold of 0.7 missed most unsupported answers.** It caught 101
   of 317, or 32% (95% CI 26% to 38%). The best threshold on the calibration
   split was 0.95, which caught 85% but was right only about half the time.
2. **Nova 2 Lite was more accurate for about the same price.** The guardrail was
   faster: 0.2 seconds at the median, against 1.2 seconds.
3. **The two-stage check did not pay off.** It cost as much as asking the model
   every time and scored lower. On the calibration split it was within 0.01 F1 of
   the model, but that did not hold on test. The splits differ: 45% of calibration
   answers were unsupported, against 35% in test.
4. **The guardrail score did not rank answers better than word overlap.** AUC was
   0.776 against 0.792, and the difference is within noise.

So the Lambda function asks the model about every answer by default. The full
[report](results/bedrock/report.md) breaks results down by task.

Run on December 24, 2026 in us-west-2, with prices from the AWS Price List that
day. These results are for this dataset, guardrail setup and prompt.

### Results by task

The best threshold depended on the task. Each task has 300 test answers. The number of unsupported
answers in each is in brackets.

| Task | Guardrail at 0.7: recall / F1 | Guardrail at 0.95: recall / F1 | Nova 2 Lite: recall / F1 |
| --- | --- | --- | --- |
| Question answering (53) | 0.72 / 0.62 | 0.92 / 0.45 | 0.60 / 0.59 |
| News summaries (68) | 0.32 / 0.43 | 0.68 / 0.53 | 0.72 / 0.77 |
| Business descriptions from JSON (196) | 0.21 / 0.34 | 0.89 / 0.79 | 0.76 / 0.83 |

For question answering, 0.7 did about as well as Nova 2 Lite, and raising it to 0.95 made F1 worse.
For descriptions written from JSON, 0.95 was much better. I split the results this way after seeing
the overall numbers, and question answering has only 53 unsupported answers, so check this on your
own data. You can filter by task in the [cutoff explorer](https://yashbhadiyadra.github.io/bedrock-grounding-bench/).

### Check the numbers yourself

[verdicts.csv](results/bedrock/verdicts.csv) has every guardrail score and model
verdict. After the [setup](#reproduce-the-baseline) below, this recomputes the
main numbers without calling AWS:

```bash
python results/bedrock/recompute.py ragtruth
```

### Local baseline on the full dataset

Word coverage, with its threshold chosen on 14,942 training answers, scored 0.636
F1 (0.608 to 0.660) on all 2,675 test answers. Flagging everything scored 0.521.

## Reproduce the baseline

Needs Python 3.10+.

```bash
git clone https://github.com/Yashbhadiyadra/bedrock-grounding-bench
cd bedrock-grounding-bench
pip install -e ".[dev]" && pytest -q
git clone https://github.com/ParticleMedia/RAGTruth ragtruth
grounding-bench run lexical --ragtruth ragtruth --runs results/lexical
grounding-bench report --ragtruth ragtruth --runs results/lexical
```

## Run it on Bedrock

Needs the setup above, AWS credentials and the
[SAM CLI](https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/install-sam-cli.html).
Bedrock calls are billed. Look up current prices for your Region and model, set
an AWS budget, and start with `--per-task 10`. Use a new `--runs`
folder if you change the guardrail or model.

```bash
sam deploy --guided       # creates the guardrail and the function

P=(--input-price X --output-price Y --unit-price Z)
S=(--ragtruth ragtruth --per-task 300 --runs runs)

grounding-bench plan "${S[@]}" "${P[@]}"   # estimate, no calls
grounding-bench run lexical "${S[@]}"
grounding-bench run guardrail "${S[@]}" "${P[@]}" --max-usd 5 --guardrail-id <GuardrailId>
grounding-bench run model "${S[@]}" "${P[@]}" --max-usd 5 --model-id <ModelId>
grounding-bench report "${S[@]}" "${P[@]}"
```

Runs save every verdict, so you can stop and resume. `--max-usd` stops new work
once the estimated spend reaches the limit. It can go over by one batch, and it
uses the prices you typed in. It does not replace an AWS budget.

To remove everything `sam deploy` created, run `sam delete`.

`runs/policy.json` holds the calibrated `low` and `high`. To use the two-stage
check, redeploy with those as the `Low` and `High` parameters. Test it on your own
data first, because it did not help in this benchmark.

## The cutoff explorer

The page in `docs/` is static HTML and JavaScript with no build step. To run it
locally:

```bash
python -m http.server -d docs
```

To test its statistics code, run `node --test tests/stats.test.mjs`.

For your own data, it picks a cutoff on half of the answers, tests it on the other
half, and repeats that 200 times. The ranges it shows are from answers the cutoff
was not picked on. The font is Atkinson Hyperlegible Next, under the
[SIL Open Font License](docs/fonts/OFL.txt).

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
IDs, scores and verdicts, not the dataset text.

## License

MIT. The font in `docs/fonts` has its own license.
