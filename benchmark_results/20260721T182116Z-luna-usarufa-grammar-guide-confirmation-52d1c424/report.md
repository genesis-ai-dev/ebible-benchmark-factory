# Does the already-frozen conservative grammar guide improve GPT-5.6 Luna on Usarufa under a contemporaneous paired rerun?

**Decision this benchmark informs:** Decide whether corpus-level grammar induction has replicated strongly enough to justify an outcome-blind second-language test.

Primary outcome: paired mean sentence chrf; baseline arm: `baseline`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 10 | 27.04 | 3.43 | 102.76 | 31.40 | 0 |
| grammar_guide | 10 | 27.46 | 3.74 | 93.43 | 31.50 | 0 |

## Paired effects

- `grammar_guide` minus `baseline`: +0.41 chrf, 95% bootstrap CI `[-1.87, +3.03]`, n=10.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
