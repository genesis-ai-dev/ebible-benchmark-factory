# Can masked-context concordances or source-only semantic scaffolds improve GPT-5.6 Luna on the five difficult Usarufa verses?

**Decision this benchmark informs:** Choose a non-example-only aid worth fresh multilingual confirmation.

Primary outcome: paired mean sentence chrf; baseline arm: `baseline`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 5 | 27.71 | 3.93 | 94.91 | 27.00 | 0 |
| combined | 5 | 26.49 | 2.42 | 99.47 | 28.20 | 0 |
| contextual_concordance | 5 | 27.10 | 2.56 | 97.65 | 27.00 | 0 |
| semantic_scaffold | 5 | 28.39 | 4.07 | 96.39 | 27.80 | 0 |

## Paired effects

- `combined` minus `baseline`: -1.22 chrf, 95% bootstrap CI `[-10.00, +5.57]`, n=5.
- `contextual_concordance` minus `baseline`: -0.61 chrf, 95% bootstrap CI `[-6.68, +4.00]`, n=5.
- `semantic_scaffold` minus `baseline`: +0.69 chrf, 95% bootstrap CI `[-2.29, +3.45]`, n=5.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
