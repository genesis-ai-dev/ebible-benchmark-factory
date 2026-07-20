# How does translation quality change as the number of retrieved gold examples increases?

**Decision this benchmark informs:** How many globally retrieved gold examples should the default isolated-verse translation prompt include?

Primary outcome: paired mean sentence chrf; baseline arm: `gold_00`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| gold_00 | 150 | 39.00 | 11.88 | 79.38 | 16.24 | 1 |
| gold_01 | 150 | 42.93 | 14.85 | 73.80 | 15.15 | 0 |
| gold_02 | 150 | 44.86 | 16.60 | 71.93 | 14.64 | 1 |
| gold_05 | 150 | 47.26 | 18.14 | 69.27 | 14.13 | 0 |
| gold_10 | 150 | 48.49 | 19.28 | 66.96 | 13.71 | 0 |
| gold_15 | 150 | 49.03 | 19.39 | 67.85 | 13.67 | 0 |
| gold_20 | 150 | 49.60 | 19.77 | 65.81 | 13.49 | 0 |
| gold_30 | 150 | 49.96 | 20.34 | 64.87 | 13.47 | 0 |
| gold_50 | 150 | 50.51 | 20.95 | 63.86 | 13.25 | 0 |

## Paired effects

- `gold_01` minus `gold_00`: +3.93 chrf, 95% bootstrap CI `[+2.47, +5.44]`, n=150.
- `gold_02` minus `gold_00`: +5.86 chrf, 95% bootstrap CI `[+4.35, +7.39]`, n=150.
- `gold_05` minus `gold_00`: +8.26 chrf, 95% bootstrap CI `[+6.71, +9.84]`, n=150.
- `gold_10` minus `gold_00`: +9.48 chrf, 95% bootstrap CI `[+7.83, +11.18]`, n=150.
- `gold_15` minus `gold_00`: +10.03 chrf, 95% bootstrap CI `[+8.32, +11.73]`, n=150.
- `gold_20` minus `gold_00`: +10.60 chrf, 95% bootstrap CI `[+8.93, +12.29]`, n=150.
- `gold_30` minus `gold_00`: +10.96 chrf, 95% bootstrap CI `[+9.20, +12.74]`, n=150.
- `gold_50` minus `gold_00`: +11.51 chrf, 95% bootstrap CI `[+9.67, +13.41]`, n=150.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
