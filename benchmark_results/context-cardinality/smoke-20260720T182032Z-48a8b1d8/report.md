# How does translation quality change as the number of retrieved gold examples increases?

**Decision this benchmark informs:** How many globally retrieved gold examples should the default isolated-verse translation prompt include?

Primary outcome: paired mean sentence chrf; baseline arm: `gold_00`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| gold_00 | 5 | 37.72 | 7.32 | 70.86 | 12.60 | 0 |
| gold_01 | 5 | 45.45 | 13.37 | 63.76 | 11.00 | 0 |
| gold_02 | 5 | 44.95 | 13.09 | 66.04 | 11.00 | 0 |
| gold_05 | 5 | 47.56 | 18.77 | 60.99 | 10.20 | 0 |
| gold_10 | 5 | 46.00 | 14.16 | 64.37 | 10.80 | 0 |
| gold_15 | 5 | 52.55 | 17.43 | 59.49 | 10.20 | 0 |
| gold_20 | 5 | 52.79 | 18.69 | 56.71 | 10.20 | 0 |
| gold_30 | 5 | 52.79 | 21.64 | 57.94 | 10.20 | 0 |
| gold_50 | 5 | 51.46 | 18.84 | 57.32 | 10.00 | 0 |

## Paired effects

- `gold_01` minus `gold_00`: +7.73 chrf, 95% bootstrap CI `[+0.57, +14.89]`, n=5.
- `gold_02` minus `gold_00`: +7.23 chrf, 95% bootstrap CI `[-3.14, +16.82]`, n=5.
- `gold_05` minus `gold_00`: +9.83 chrf, 95% bootstrap CI `[-2.79, +23.93]`, n=5.
- `gold_10` minus `gold_00`: +8.28 chrf, 95% bootstrap CI `[-1.22, +17.78]`, n=5.
- `gold_15` minus `gold_00`: +14.83 chrf, 95% bootstrap CI `[+7.38, +22.28]`, n=5.
- `gold_20` minus `gold_00`: +15.07 chrf, 95% bootstrap CI `[+9.21, +21.85]`, n=5.
- `gold_30` minus `gold_00`: +15.06 chrf, 95% bootstrap CI `[+6.44, +25.53]`, n=5.
- `gold_50` minus `gold_00`: +13.74 chrf, 95% bootstrap CI `[+6.51, +21.16]`, n=5.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
