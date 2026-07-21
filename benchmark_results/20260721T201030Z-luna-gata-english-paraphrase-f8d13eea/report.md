# Can a human same-verse English alternate improve Luna's Gata' output beyond 20 gold examples?

**Decision this benchmark informs:** Decide whether same-language source triangulation is a useful non-example aid worth multilingual confirmation.

Primary outcome: paired mean sentence chrf; baseline arm: `gold_20`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| fbv_reference | 10 | 30.92 | 5.35 | 91.22 | 66.10 | 0 |
| gold_20 | 10 | 32.19 | 5.26 | 95.11 | 66.70 | 0 |
| pev_paraphrase | 10 | 34.91 | 6.21 | 95.33 | 67.60 | 0 |

## Paired effects

- `fbv_reference` minus `gold_20`: -1.27 chrf, 95% bootstrap CI `[-5.75, +3.45]`, n=10.
- `pev_paraphrase` minus `gold_20`: +2.72 chrf, 95% bootstrap CI `[-1.38, +6.55]`, n=10.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
