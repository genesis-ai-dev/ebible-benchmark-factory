# Can an approved-target character language model select better Luna translations on fresh Usarufa verses?

**Decision this benchmark informs:** Decide whether target-corpus fluency selection is a confirmed quality aid beyond adding examples.

Primary outcome: paired mean sentence chrf; baseline arm: `candidate_1`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| candidate_1 | 12 | 20.46 | 2.39 | 113.96 | 23.25 | 0 |
| candidate_2 | 12 | 22.05 | 2.70 | 118.71 | 23.08 | 0 |
| candidate_3 | 12 | 22.82 | 2.95 | 118.58 | 24.17 | 0 |

## Paired effects

- `candidate_2` minus `candidate_1`: +1.59 chrf, 95% bootstrap CI `[-0.09, +3.52]`, n=12.
- `candidate_3` minus `candidate_1`: +2.37 chrf, 95% bootstrap CI `[+0.46, +4.50]`, n=12.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
