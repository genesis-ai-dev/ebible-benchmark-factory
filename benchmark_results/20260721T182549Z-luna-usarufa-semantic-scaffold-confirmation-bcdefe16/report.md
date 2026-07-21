# Does a frozen source-only semantic decomposition improve GPT-5.6 Luna on Usarufa without any target-side alignment hints?

**Decision this benchmark informs:** Determine whether source clarification is a language-agnostic non-example aid worth fresh multilingual confirmation.

Primary outcome: paired mean sentence chrf; baseline arm: `baseline`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 10 | 28.21 | 3.61 | 100.62 | 31.80 | 0 |
| semantic_scaffold | 10 | 26.94 | 3.43 | 102.21 | 32.40 | 0 |

## Paired effects

- `semantic_scaffold` minus `baseline`: -1.27 chrf, 95% bootstrap CI `[-3.26, +0.74]`, n=10.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
