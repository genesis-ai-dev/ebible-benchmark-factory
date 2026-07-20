# How does translation quality change as unverified targets in a fixed 15-example context are progressively corrected to gold?

**Decision this benchmark informs:** Whether raw drafts may be used as reusable context, and how much human correction is needed before that context provides future translation value.

Primary outcome: paired mean sentence chrf; baseline arm: `corrected_00`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| corrected_00 | 120 | 42.22 | 16.33 | 71.61 | 13.93 | 2 |
| corrected_05 | 120 | 43.10 | 17.16 | 69.13 | 13.62 | 0 |
| corrected_10 | 120 | 43.30 | 17.37 | 69.64 | 13.52 | 1 |
| corrected_15 | 120 | 42.95 | 17.01 | 69.87 | 13.50 | 1 |

## Paired effects

- `corrected_05` minus `corrected_00`: +0.88 chrf, 95% bootstrap CI `[-0.02, +1.82]`, n=120.
- `corrected_10` minus `corrected_00`: +1.08 chrf, 95% bootstrap CI `[-0.10, +2.31]`, n=120.
- `corrected_15` minus `corrected_00`: +0.74 chrf, 95% bootstrap CI `[-0.90, +2.31]`, n=120.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
