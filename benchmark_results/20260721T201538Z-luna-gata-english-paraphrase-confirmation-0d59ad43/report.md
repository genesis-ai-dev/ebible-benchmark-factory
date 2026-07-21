# Does the PEV same-verse English paraphrase confirm as an improvement for Luna's Gata' translation?

**Decision this benchmark informs:** Confirm or reject PEV semantic explicitation as a non-example Gata' aid before any multilingual replication.

Primary outcome: paired mean sentence chrf; baseline arm: `gold_20`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| gold_20 | 30 | 34.11 | 6.20 | 85.66 | 74.70 | 0 |
| pev_paraphrase | 30 | 33.92 | 6.32 | 86.86 | 74.70 | 0 |

## Paired effects

- `pev_paraphrase` minus `gold_20`: -0.19 chrf, 95% bootstrap CI `[-1.90, +1.45]`, n=30.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
