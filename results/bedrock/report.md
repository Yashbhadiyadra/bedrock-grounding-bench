Run on December 24, 2026 in us-west-2 with `global.amazon.nova-2-lite-v1:0` and a
guardrail with only a contextual grounding filter. No calls failed.

Calibration: 900 of 900 answers scored by every judge. Test: 900 of 900, from 410 sources. 35% of test answers are unsupported.

| System | Precision | Recall | F1 (95% CI) | Accuracy | USD per 1,000 | Setup |
|---|---|---|---|---|---|---|
| flag everything | 0.352 | 1.000 | 0.521 | 0.352 | 0 | reference |
| lexical | 0.446 | 0.931 | 0.603 (0.561 to 0.642) | 0.569 | 0.00 | threshold 0.785 |
| guardrail | 0.524 | 0.849 | 0.648 (0.604 to 0.689) | 0.676 | 0.37 | threshold 0.950 |
| lexical + model | 0.584 | 0.852 | 0.693 (0.651 to 0.731) | 0.734 | 0.08 | model asked for 20% |
| guardrail + model | 0.548 | 0.852 | 0.667 (0.622 to 0.707) | 0.700 | 0.41 | model asked for 8% |
| model | 0.839 | 0.722 | 0.776 (0.738 to 0.811) | 0.853 | 0.42 | every answer |

F1 difference from asking the model every time (95% CI):

- lexical: -0.224 to -0.126
- guardrail: -0.175 to -0.086
- lexical + model: -0.127 to -0.041
- guardrail + model: -0.155 to -0.068

AUC, 0.5 is chance:

- lexical: 0.792
- guardrail: 0.776

F1 by task:

| System | QA | Summary | Data2txt |
|---|---|---|---|
| flag everything | 0.300 | 0.370 | 0.790 |
| lexical | 0.366 | 0.458 | 0.790 |
| guardrail | 0.447 | 0.535 | 0.793 |
| lexical + model | 0.490 | 0.532 | 0.802 |
| guardrail + model | 0.456 | 0.566 | 0.811 |
| model | 0.593 | 0.772 | 0.834 |
