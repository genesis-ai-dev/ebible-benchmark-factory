# How does translation quality change as unverified targets in a fixed 15-example context are progressively corrected to gold?

**Decision this benchmark informs:** Whether raw drafts may be used as reusable context, and how much human correction is needed before that context provides future translation value.

Primary outcome: paired mean sentence chrf; baseline arm: `corrected_00`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| corrected_00 | 5 | 43.00 | 12.70 | 77.22 | 14.60 | 0 |
| corrected_05 | 5 | 34.33 | 12.52 | 101.11 | 16.60 | 1 |
| corrected_10 | 5 | 46.92 | 14.47 | 76.67 | 14.60 | 0 |
| corrected_15 | 5 | 37.56 | 11.29 | 104.86 | 16.80 | 1 |

## Paired effects

- `corrected_05` minus `corrected_00`: -8.67 chrf, 95% bootstrap CI `[-29.84, +4.11]`, n=5.
- `corrected_10` minus `corrected_00`: +3.92 chrf, 95% bootstrap CI `[-3.53, +11.83]`, n=5.
- `corrected_15` minus `corrected_00`: -5.44 chrf, 95% bootstrap CI `[-29.05, +11.04]`, n=5.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
