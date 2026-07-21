# Does applying structured source/alignment aids only when ordinary retrieval has an exact content-word gap improve GPT-5.6 Luna on fresh Usarufa verses?

**Decision this benchmark informs:** Decide whether coverage-gated structured aids merit multilingual confirmation.

Primary outcome: paired mean sentence chrf; baseline arm: `baseline`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 10 | 27.96 | 3.13 | 103.57 | 32.20 | 0 |
| coverage_gated_aid | 10 | 26.46 | 3.41 | 100.62 | 32.00 | 0 |

## Paired effects

- `coverage_gated_aid` minus `baseline`: -1.49 chrf, 95% bootstrap CI `[-4.20, +1.05]`, n=10.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
