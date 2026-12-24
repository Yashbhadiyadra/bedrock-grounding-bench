Calibration: 14942 of 14942 answers scored by every judge. Test: 2675 of 2675, from 450 sources. 35% of test answers are unsupported.

| System | Precision | Recall | F1 (95% CI) | Accuracy | USD per 1,000 | Setup |
|---|---|---|---|---|---|---|
| flag everything | 0.353 | 1.000 | 0.521 | 0.353 | 0 | reference |
| lexical | 0.510 | 0.846 | 0.636 (0.608 to 0.660) | 0.659 | n/a | threshold 0.709 |

AUC, 0.5 is chance:

- lexical: 0.794

F1 by task:

| System | QA | Summary | Data2txt |
|---|---|---|---|
| flag everything | 0.309 | 0.370 | 0.783 |
| lexical | 0.416 | 0.436 | 0.784 |
