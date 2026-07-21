# Do corpus-only bidirectional IBM Model 1 lexical hints improve GPT-5.6 Luna on the five previously inspected Usarufa verses?

**Decision this benchmark informs:** Decide whether lightweight language-resource-free alignment hints merit a larger multilingual confirmation benchmark.

Primary outcome: paired mean sentence chrf; baseline arm: `baseline`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| alignment_hints | 5 | 25.79 | 3.26 | 95.22 | 27.00 | 0 |
| baseline | 5 | 27.63 | 3.89 | 95.71 | 27.80 | 0 |

## Paired effects

- `alignment_hints` minus `baseline`: -1.84 chrf, 95% bootstrap CI `[-4.18, +0.18]`, n=5.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
