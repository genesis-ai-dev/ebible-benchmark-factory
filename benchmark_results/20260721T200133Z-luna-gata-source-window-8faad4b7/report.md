# Does source-only English passage context improve Luna's Gata' output beyond 20 gold examples?

**Decision this benchmark informs:** Decide whether untranslated neighboring source verses are a safe production aid worth multilingual confirmation.

Primary outcome: paired mean sentence chrf; baseline arm: `gold_20`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| gold_20 | 12 | 30.78 | 4.09 | 88.11 | 72.67 | 0 |
| source_window_3 | 12 | 30.65 | 5.89 | 87.18 | 76.25 | 0 |

## Paired effects

- `source_window_3` minus `gold_20`: -0.13 chrf, 95% bootstrap CI `[-2.42, +2.63]`, n=12.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
