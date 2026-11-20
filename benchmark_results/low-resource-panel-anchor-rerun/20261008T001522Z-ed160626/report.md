# With reasoning given its own budget, how do zero- and three-example anchor scores change for stored reasoning models whose anchors were truncated?

**Decision this benchmark informs:** Decide whether the stored context curves (0/3/10 examples) for reasoning models were artefacts of the shared reasoning/answer token cap.

Primary outcome: paired mean sentence chrf; baseline arm: `opus55`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| haiku55 | 16 | 15.52 | 1.43 | 124.10 | 60.12 | 0 |
| kimi_k3 | 16 | 19.81 | 2.36 | 110.34 | 56.00 | 0 |
| opus55 | 16 | 24.16 | 2.91 | 105.55 | 54.38 | 0 |
| sol61 | 16 | 27.03 | 3.82 | 101.66 | 48.81 | 0 |

## Paired effects

- `haiku55` minus `opus55`: -8.64 chrf, 95% bootstrap CI `[-13.85, -3.87]`, n=16.
- `kimi_k3` minus `opus55`: -4.35 chrf, 95% bootstrap CI `[-6.82, -1.53]`, n=16.
- `sol61` minus `opus55`: +2.87 chrf, 95% bootstrap CI `[-0.51, +6.65]`, n=16.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
