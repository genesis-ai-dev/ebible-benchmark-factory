# Does low hidden reasoning improve Luna's Gata' translation relative to reasoning disabled?

**Decision this benchmark informs:** Decide whether reasoning effort is a promising non-example translation aid worth a larger multilingual confirmation.

Primary outcome: paired mean sentence chrf; baseline arm: `reasoning_none`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| reasoning_low | 15 | 34.55 | 7.39 | 89.12 | 65.80 | 0 |
| reasoning_none | 15 | 36.05 | 6.50 | 87.60 | 63.47 | 0 |

## Paired effects

- `reasoning_low` minus `reasoning_none`: -1.50 chrf, 95% bootstrap CI `[-3.09, +0.03]`, n=15.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
