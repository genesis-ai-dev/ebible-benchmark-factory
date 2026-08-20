# Does the gold-best of N independent Luna translations improve with N across the sparse eight-language panel?

**Decision this benchmark informs:** Decide whether a better draft exists in a multi-sample pool often enough to justify later picker research.

Primary outcome: paired mean sentence chrf; baseline arm: `candidate_1`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| candidate_1 | 40 | 34.30 | 6.55 | 86.71 | 54.00 | 0 |
| candidate_2 | 40 | 34.46 | 7.42 | 87.40 | 54.35 | 0 |
| candidate_3 | 40 | 35.65 | 7.11 | 86.69 | 53.45 | 0 |
| candidate_4 | 40 | 35.17 | 7.51 | 85.56 | 53.45 | 0 |
| candidate_5 | 40 | 34.81 | 7.29 | 86.92 | 52.77 | 0 |
| candidate_6 | 40 | 34.37 | 6.63 | 85.92 | 52.88 | 0 |
| candidate_7 | 40 | 35.61 | 7.04 | 84.67 | 52.70 | 0 |
| candidate_8 | 40 | 34.83 | 6.71 | 88.02 | 53.23 | 0 |

## Paired effects

- `candidate_2` minus `candidate_1`: +0.16 chrf, 95% bootstrap CI `[-1.14, +1.52]`, n=40.
- `candidate_3` minus `candidate_1`: +1.35 chrf, 95% bootstrap CI `[+0.28, +2.55]`, n=40.
- `candidate_4` minus `candidate_1`: +0.88 chrf, 95% bootstrap CI `[-0.39, +2.36]`, n=40.
- `candidate_5` minus `candidate_1`: +0.51 chrf, 95% bootstrap CI `[-1.03, +2.00]`, n=40.
- `candidate_6` minus `candidate_1`: +0.07 chrf, 95% bootstrap CI `[-0.98, +1.08]`, n=40.
- `candidate_7` minus `candidate_1`: +1.32 chrf, 95% bootstrap CI `[+0.19, +2.48]`, n=40.
- `candidate_8` minus `candidate_1`: +0.53 chrf, 95% bootstrap CI `[-0.87, +1.94]`, n=40.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
