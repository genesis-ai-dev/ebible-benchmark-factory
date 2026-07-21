# Does one high-confidence corpus-wide differential lexical signal improve Luna's Gata' translations beyond 20 gold examples alone?

**Decision this benchmark informs:** Decide whether repeated source-matched target association deserves cross-language validation.

Primary outcome: paired mean sentence chrf; baseline arm: `gold_20`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| differential_lexicon | 10 | 34.93 | 4.19 | 90.13 | 102.40 | 0 |
| gold_20 | 10 | 35.79 | 4.89 | 91.79 | 109.80 | 0 |

## Paired effects

- `differential_lexicon` minus `gold_20`: -0.86 chrf, 95% bootstrap CI `[-4.79, +3.05]`, n=10.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
