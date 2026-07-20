# Does the all-gold retrieved-example cardinality curve replicate with Claude Fable 5 when reasoning is disabled?

**Decision this benchmark informs:** How many retrieved gold examples should a Claude Fable 5 isolated-verse prompt include?

Primary outcome: paired mean sentence chrf; baseline arm: `gold_00`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| gold_00 | 5 | 0.00 | 0.00 | 200.00 | 27.00 | 5 |
| gold_01 | 5 | 0.00 | 0.00 | 200.00 | 27.00 | 5 |
| gold_02 | 5 | 0.00 | 0.00 | 200.00 | 27.00 | 5 |
| gold_05 | 5 | 0.00 | 0.00 | 200.00 | 27.00 | 5 |
| gold_10 | 5 | 0.00 | 0.00 | 200.00 | 27.00 | 5 |
| gold_15 | 5 | 0.00 | 0.00 | 200.00 | 27.00 | 5 |
| gold_20 | 5 | 0.00 | 0.00 | 200.00 | 27.00 | 5 |
| gold_30 | 5 | 0.00 | 0.00 | 200.00 | 27.00 | 5 |
| gold_50 | 5 | 0.00 | 0.00 | 200.00 | 27.00 | 5 |

## Paired effects

- `gold_01` minus `gold_00`: +0.00 chrf, 95% bootstrap CI `[+0.00, +0.00]`, n=5.
- `gold_02` minus `gold_00`: +0.00 chrf, 95% bootstrap CI `[+0.00, +0.00]`, n=5.
- `gold_05` minus `gold_00`: +0.00 chrf, 95% bootstrap CI `[+0.00, +0.00]`, n=5.
- `gold_10` minus `gold_00`: +0.00 chrf, 95% bootstrap CI `[+0.00, +0.00]`, n=5.
- `gold_15` minus `gold_00`: +0.00 chrf, 95% bootstrap CI `[+0.00, +0.00]`, n=5.
- `gold_20` minus `gold_00`: +0.00 chrf, 95% bootstrap CI `[+0.00, +0.00]`, n=5.
- `gold_30` minus `gold_00`: +0.00 chrf, 95% bootstrap CI `[+0.00, +0.00]`, n=5.
- `gold_50` minus `gold_00`: +0.00 chrf, 95% bootstrap CI `[+0.00, +0.00]`, n=5.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
