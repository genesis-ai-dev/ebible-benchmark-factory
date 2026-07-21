# Does a compact machine-attested contrast glossary improve Luna's Gata' translations beyond the same 20 gold examples alone?

**Decision this benchmark informs:** Decide whether compact corpus-induced terminology deserves a fresh cross-language confirmation.

Primary outcome: paired mean sentence chrf; baseline arm: `gold_20_fresh`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| attested_glossary | 10 | 37.32 | 4.66 | 94.15 | 102.90 | 0 |
| gold_20_fresh | 10 | 39.24 | 5.95 | 89.32 | 95.80 | 0 |

## Paired effects

- `attested_glossary` minus `gold_20_fresh`: -1.92 chrf, 95% bootstrap CI `[-5.65, +1.62]`, n=10.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
