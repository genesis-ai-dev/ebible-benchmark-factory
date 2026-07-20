# Does the all-gold retrieved-example cardinality curve replicate with Claude Sonnet 4.6 when reasoning is disabled?

**Decision this benchmark informs:** How many retrieved gold examples should the default Claude Sonnet 4.6 isolated-verse prompt include?

Primary outcome: paired mean sentence chrf; baseline arm: `gold_00`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| gold_00 | 50 | 56.75 | 28.66 | 54.51 | 11.94 | 0 |
| gold_01 | 50 | 56.93 | 28.99 | 53.10 | 11.90 | 0 |
| gold_02 | 50 | 57.98 | 29.17 | 52.12 | 11.54 | 0 |
| gold_05 | 50 | 58.81 | 30.20 | 51.06 | 11.42 | 0 |
| gold_10 | 50 | 59.25 | 30.72 | 51.01 | 11.24 | 0 |
| gold_15 | 50 | 59.98 | 31.71 | 49.34 | 11.18 | 0 |
| gold_20 | 50 | 60.39 | 31.26 | 50.29 | 11.24 | 0 |
| gold_30 | 50 | 60.74 | 32.06 | 49.23 | 11.04 | 0 |
| gold_50 | 50 | 60.66 | 32.71 | 49.13 | 11.02 | 0 |

## Paired effects

- `gold_01` minus `gold_00`: +0.18 chrf, 95% bootstrap CI `[-1.40, +1.76]`, n=50.
- `gold_02` minus `gold_00`: +1.23 chrf, 95% bootstrap CI `[-0.58, +3.26]`, n=50.
- `gold_05` minus `gold_00`: +2.06 chrf, 95% bootstrap CI `[+0.25, +3.93]`, n=50.
- `gold_10` minus `gold_00`: +2.50 chrf, 95% bootstrap CI `[+0.73, +4.33]`, n=50.
- `gold_15` minus `gold_00`: +3.23 chrf, 95% bootstrap CI `[+1.30, +5.23]`, n=50.
- `gold_20` minus `gold_00`: +3.64 chrf, 95% bootstrap CI `[+1.66, +5.70]`, n=50.
- `gold_30` minus `gold_00`: +3.99 chrf, 95% bootstrap CI `[+2.13, +5.92]`, n=50.
- `gold_50` minus `gold_00`: +3.91 chrf, 95% bootstrap CI `[+2.04, +5.93]`, n=50.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
