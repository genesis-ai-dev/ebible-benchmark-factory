# Does frozen reference-free chrF-MBR improve exact-prompt GPT-5.6 Luna selection on twelve new Usarufa verses?

**Decision this benchmark informs:** Decide whether three-draw consensus is the first confirmed language-agnostic aid beyond adding examples.

Primary outcome: paired mean sentence chrf; baseline arm: `candidate_1`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| candidate_1 | 12 | 25.75 | 5.08 | 93.74 | 30.17 | 0 |
| candidate_2 | 12 | 24.92 | 4.58 | 97.26 | 31.00 | 0 |
| candidate_3 | 12 | 26.09 | 4.89 | 97.94 | 30.75 | 0 |

## Paired effects

- `candidate_2` minus `candidate_1`: -0.83 chrf, 95% bootstrap CI `[-3.35, +1.60]`, n=12.
- `candidate_3` minus `candidate_1`: +0.34 chrf, 95% bootstrap CI `[-1.69, +2.33]`, n=12.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
