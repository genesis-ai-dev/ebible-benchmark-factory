# For GPT-5.6 Luna on the frozen eight-language panel, does translation quality continue to improve from 10 to 15 and from 15 to 20 approved examples?

**Decision this benchmark informs:** Choose the smallest of 10, 15, or 20 retrieved gold examples that preserves Luna translation quality without paying for unsupported context.

Primary outcome: paired mean sentence chrf; baseline arm: `k10`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| k10 | 24 | 34.87 | 7.78 | 85.76 | 42.67 | 0 |
| k15 | 24 | 35.51 | 7.32 | 89.49 | 44.00 | 0 |
| k20 | 24 | 38.33 | 9.16 | 84.83 | 41.29 | 0 |

## Paired effects

- `k15` minus `k10`: +0.64 chrf, 95% bootstrap CI `[-1.47, +2.74]`, n=24.
- `k20` minus `k10`: +3.46 chrf, 95% bootstrap CI `[+0.99, +5.90]`, n=24.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
