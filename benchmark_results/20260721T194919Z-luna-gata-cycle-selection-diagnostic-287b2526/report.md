# Can independent Gata'-to-English cycle consistency select the better member of frozen Gata' candidate pairs?

**Decision this benchmark informs:** Decide whether backtranslation scoring merits a fresh same-prompt multi-candidate confirmation.

Primary outcome: paired mean sentence chrf; baseline arm: `backtranslate_gold_20`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| backtranslate_differential_lexicon | 10 | 65.92 | 46.81 | 41.86 | 13.00 | 0 |
| backtranslate_gold_20 | 10 | 61.06 | 38.40 | 49.30 | 16.50 | 0 |

## Paired effects

- `backtranslate_differential_lexicon` minus `backtranslate_gold_20`: +4.86 chrf, 95% bootstrap CI `[-0.46, +11.42]`, n=10.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
