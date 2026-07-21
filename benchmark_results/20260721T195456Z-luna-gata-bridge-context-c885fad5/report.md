# Does a same-verse high-resource bridge translation improve Luna's Gata' output beyond 20 gold Gata' examples?

**Decision this benchmark informs:** Decide whether bridge-language context is the first non-example-only aid worth multilingual confirmation.

Primary outcome: paired mean sentence chrf; baseline arm: `gold_20`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| gold_20 | 10 | 34.03 | 5.82 | 88.25 | 72.50 | 0 |
| hindi_bridge | 10 | 33.70 | 6.15 | 87.36 | 71.20 | 0 |
| odia_bridge | 10 | 30.77 | 4.60 | 91.53 | 75.80 | 0 |

## Paired effects

- `hindi_bridge` minus `gold_20`: -0.33 chrf, 95% bootstrap CI `[-1.77, +1.07]`, n=10.
- `odia_bridge` minus `gold_20`: -3.26 chrf, 95% bootstrap CI `[-6.33, -0.52]`, n=10.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
