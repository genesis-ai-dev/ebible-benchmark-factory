# For GPT-5.6 Luna on the frozen eight-language panel, does translation quality continue to improve from 10 to 15 and from 15 to 20 approved examples?

**Decision this benchmark informs:** Choose the smallest of 10, 15, or 20 retrieved gold examples that preserves Luna translation quality without paying for unsupported context.

Primary outcome: paired mean sentence chrf; baseline arm: `k10`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| k10 | 1 | 44.93 | 6.02 | 79.17 | 66.00 | 0 |
| k15 | 1 | 47.83 | 6.25 | 79.17 | 62.00 | 0 |
| k20 | 1 | 47.62 | 6.38 | 75.00 | 63.00 | 0 |

## Paired effects

- `k15` minus `k10`: inference unavailable with n=1 paired unit; at least two are required.
- `k20` minus `k10`: inference unavailable with n=1 paired unit; at least two are required.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
