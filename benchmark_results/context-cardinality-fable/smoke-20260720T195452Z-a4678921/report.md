# Does the all-gold retrieved-example cardinality curve replicate with Claude Fable 5 at its lowest supported reasoning effort?

**Decision this benchmark informs:** How many retrieved gold examples should a Claude Fable 5 isolated-verse prompt include?

Primary outcome: paired mean sentence chrf; baseline arm: `gold_00`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| gold_00 | 5 | 44.15 | 23.60 | 63.63 | 16.40 | 0 |
| gold_01 | 5 | 47.66 | 23.43 | 55.94 | 15.20 | 0 |
| gold_02 | 5 | 44.81 | 19.68 | 60.65 | 15.00 | 0 |
| gold_05 | 5 | 46.75 | 22.14 | 59.59 | 14.80 | 0 |
| gold_10 | 5 | 47.67 | 23.40 | 57.86 | 14.40 | 0 |
| gold_15 | 5 | 55.63 | 31.72 | 47.32 | 13.60 | 0 |
| gold_20 | 5 | 53.50 | 32.71 | 51.91 | 13.40 | 0 |
| gold_30 | 5 | 51.99 | 27.22 | 51.53 | 13.60 | 0 |
| gold_50 | 5 | 53.45 | 32.30 | 53.41 | 14.00 | 0 |

## Paired effects

- `gold_01` minus `gold_00`: +3.51 chrf, 95% bootstrap CI `[-1.05, +6.75]`, n=5.
- `gold_02` minus `gold_00`: +0.67 chrf, 95% bootstrap CI `[-6.02, +6.45]`, n=5.
- `gold_05` minus `gold_00`: +2.60 chrf, 95% bootstrap CI `[-5.08, +10.13]`, n=5.
- `gold_10` minus `gold_00`: +3.52 chrf, 95% bootstrap CI `[-4.28, +12.25]`, n=5.
- `gold_15` minus `gold_00`: +11.48 chrf, 95% bootstrap CI `[+5.26, +18.16]`, n=5.
- `gold_20` minus `gold_00`: +9.35 chrf, 95% bootstrap CI `[+6.48, +14.20]`, n=5.
- `gold_30` minus `gold_00`: +7.84 chrf, 95% bootstrap CI `[-1.10, +15.03]`, n=5.
- `gold_50` minus `gold_00`: +9.30 chrf, 95% bootstrap CI `[+5.26, +14.28]`, n=5.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
