# Does PEV improve Luna's Gata' translation when its source-only expansion ratio is between 2x and 3x?

**Decision this benchmark informs:** Confirm or finally reject the outcome-discovered moderate-expansion applicability gate.

Primary outcome: paired mean sentence chrf; baseline arm: `gold_20`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| gold_20 | 24 | 33.16 | 5.14 | 90.35 | 80.00 | 0 |
| pev_paraphrase | 24 | 32.31 | 5.08 | 91.62 | 82.08 | 0 |

## Paired effects

- `pev_paraphrase` minus `gold_20`: -0.86 chrf, 95% bootstrap CI `[-2.59, +0.71]`, n=24.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
