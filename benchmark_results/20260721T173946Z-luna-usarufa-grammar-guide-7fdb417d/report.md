# Does a reusable corpus-induced conservative grammar guide improve GPT-5.6 Luna on the ten fresh Usarufa verses?

**Decision this benchmark informs:** Decide whether corpus-level grammar induction is promising enough to rerun with a fresh paired baseline after the API budget resets.

Primary outcome: paired mean sentence chrf; baseline arm: `grammar_guide`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| grammar_guide | 10 | 29.74 | 4.05 | 99.62 | 31.10 | 0 |

## Paired effects


## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
