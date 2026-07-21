# Do source-only masked contrast pairs improve Luna's Gata' translations beyond the same number of ordinary gold examples?

**Decision this benchmark informs:** Decide whether masked contrast retrieval merits a fresh cross-language confirmation as a language-agnostic terminology aid.

Primary outcome: paired mean sentence chrf; baseline arm: `gold_26`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| gold_20 | 10 | 39.09 | 6.00 | 86.33 | 93.50 | 0 |
| gold_26 | 10 | 38.77 | 5.47 | 87.99 | 98.70 | 0 |
| masked_contrast | 10 | 38.60 | 5.57 | 87.15 | 98.90 | 0 |

## Paired effects

- `gold_20` minus `gold_26`: +0.31 chrf, 95% bootstrap CI `[-1.98, +2.83]`, n=10.
- `masked_contrast` minus `gold_26`: -0.17 chrf, 95% bootstrap CI `[-1.71, +1.38]`, n=10.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
