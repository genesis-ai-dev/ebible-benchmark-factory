# Does the all-gold retrieved-example cardinality curve replicate with Claude Sonnet 4.6 when reasoning is disabled?

**Decision this benchmark informs:** How many retrieved gold examples should the default Claude Sonnet 4.6 isolated-verse prompt include?

Primary outcome: paired mean sentence chrf; baseline arm: `gold_00`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| gold_00 | 5 | 48.23 | 21.91 | 60.20 | 17.20 | 0 |
| gold_01 | 5 | 47.33 | 21.67 | 60.40 | 17.00 | 0 |
| gold_02 | 5 | 47.33 | 18.75 | 61.04 | 17.20 | 0 |
| gold_05 | 5 | 45.33 | 17.49 | 64.00 | 17.80 | 0 |
| gold_10 | 5 | 49.70 | 20.61 | 60.73 | 17.40 | 0 |
| gold_15 | 5 | 45.23 | 17.37 | 62.46 | 17.40 | 0 |
| gold_20 | 5 | 50.04 | 20.68 | 58.15 | 16.60 | 0 |
| gold_30 | 5 | 50.13 | 21.69 | 58.62 | 16.80 | 0 |
| gold_50 | 5 | 48.12 | 22.28 | 59.50 | 16.80 | 0 |

## Paired effects

- `gold_01` minus `gold_00`: -0.90 chrf, 95% bootstrap CI `[-2.29, +0.81]`, n=5.
- `gold_02` minus `gold_00`: -0.90 chrf, 95% bootstrap CI `[-3.51, +1.70]`, n=5.
- `gold_05` minus `gold_00`: -2.90 chrf, 95% bootstrap CI `[-6.65, +0.77]`, n=5.
- `gold_10` minus `gold_00`: +1.47 chrf, 95% bootstrap CI `[-3.33, +7.20]`, n=5.
- `gold_15` minus `gold_00`: -3.01 chrf, 95% bootstrap CI `[-6.67, +0.69]`, n=5.
- `gold_20` minus `gold_00`: +1.80 chrf, 95% bootstrap CI `[-2.67, +7.31]`, n=5.
- `gold_30` minus `gold_00`: +1.90 chrf, 95% bootstrap CI `[-4.24, +9.22]`, n=5.
- `gold_50` minus `gold_00`: -0.11 chrf, 95% bootstrap CI `[-3.28, +3.05]`, n=5.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
