# Does the all-gold retrieved-example cardinality curve replicate with Claude Fable 5 at its lowest supported reasoning effort?

**Decision this benchmark informs:** How many retrieved gold examples should a Claude Fable 5 isolated-verse prompt include?

Primary outcome: paired mean sentence chrf; baseline arm: `gold_00`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| gold_00 | 25 | 57.82 | 31.43 | 52.98 | 12.32 | 0 |
| gold_01 | 25 | 60.00 | 36.81 | 48.96 | 11.20 | 0 |
| gold_02 | 25 | 61.49 | 36.78 | 45.55 | 10.56 | 0 |
| gold_05 | 25 | 60.17 | 33.34 | 48.36 | 11.12 | 0 |
| gold_10 | 25 | 60.88 | 34.65 | 46.69 | 10.80 | 0 |
| gold_15 | 25 | 61.50 | 35.31 | 44.50 | 10.44 | 0 |
| gold_20 | 25 | 61.27 | 35.89 | 44.60 | 10.64 | 0 |
| gold_30 | 25 | 61.88 | 35.94 | 44.21 | 10.56 | 0 |
| gold_50 | 25 | 62.62 | 36.43 | 44.50 | 10.64 | 0 |

## Paired effects

- `gold_01` minus `gold_00`: +2.18 chrf, 95% bootstrap CI `[-1.70, +5.79]`, n=25.
- `gold_02` minus `gold_00`: +3.67 chrf, 95% bootstrap CI `[+0.39, +7.09]`, n=25.
- `gold_05` minus `gold_00`: +2.35 chrf, 95% bootstrap CI `[-1.99, +6.60]`, n=25.
- `gold_10` minus `gold_00`: +3.06 chrf, 95% bootstrap CI `[-1.44, +7.26]`, n=25.
- `gold_15` minus `gold_00`: +3.68 chrf, 95% bootstrap CI `[-1.05, +8.42]`, n=25.
- `gold_20` minus `gold_00`: +3.45 chrf, 95% bootstrap CI `[-0.80, +7.24]`, n=25.
- `gold_30` minus `gold_00`: +4.06 chrf, 95% bootstrap CI `[-0.27, +7.87]`, n=25.
- `gold_50` minus `gold_00`: +4.80 chrf, 95% bootstrap CI `[+2.04, +7.65]`, n=25.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
