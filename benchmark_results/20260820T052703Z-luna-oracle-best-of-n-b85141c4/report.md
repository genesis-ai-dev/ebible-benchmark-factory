# Does the gold-best of N independent Luna translations improve with N across the sparse eight-language panel?

**Decision this benchmark informs:** Decide whether a better draft exists in a multi-sample pool often enough to justify later picker research.

Primary outcome: paired mean sentence chrf; baseline arm: `candidate_1`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| candidate_1 | 3 | 46.18 | 7.13 | 80.89 | 98.33 | 0 |
| candidate_2 | 3 | 48.62 | 6.88 | 78.69 | 98.00 | 0 |
| candidate_3 | 3 | 44.98 | 5.54 | 84.94 | 94.67 | 0 |
| candidate_4 | 3 | 46.82 | 5.02 | 81.56 | 87.67 | 0 |
| candidate_5 | 3 | 47.21 | 7.18 | 81.30 | 88.33 | 0 |
| candidate_6 | 3 | 48.76 | 6.95 | 76.54 | 88.33 | 0 |
| candidate_7 | 3 | 46.99 | 5.99 | 77.82 | 91.33 | 0 |
| candidate_8 | 3 | 46.54 | 5.82 | 82.33 | 94.33 | 0 |

## Paired effects

- `candidate_2` minus `candidate_1`: +2.44 chrf, 95% bootstrap CI `[-0.81, +6.78]`, n=3.
- `candidate_3` minus `candidate_1`: -1.20 chrf, 95% bootstrap CI `[-3.91, +1.86]`, n=3.
- `candidate_4` minus `candidate_1`: +0.64 chrf, 95% bootstrap CI `[-4.34, +7.36]`, n=3.
- `candidate_5` minus `candidate_1`: +1.03 chrf, 95% bootstrap CI `[-1.36, +3.31]`, n=3.
- `candidate_6` minus `candidate_1`: +2.58 chrf, 95% bootstrap CI `[-0.96, +8.92]`, n=3.
- `candidate_7` minus `candidate_1`: +0.82 chrf, 95% bootstrap CI `[-2.56, +7.26]`, n=3.
- `candidate_8` minus `candidate_1`: +0.36 chrf, 95% bootstrap CI `[-5.53, +9.04]`, n=3.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
