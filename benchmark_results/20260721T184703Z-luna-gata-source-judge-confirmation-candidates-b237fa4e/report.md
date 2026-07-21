# Can exact-prompt Luna candidate diversity support an outcome-blind source-grounded selection confirmation in Gata'?

**Decision this benchmark informs:** Generate the frozen candidate sets for a different-language confirmation without inspecting gold outcomes before adjudication.

Primary outcome: paired mean sentence chrf; baseline arm: `candidate_1`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| candidate_1 | 10 | 34.27 | 3.67 | 86.92 | 68.30 | 0 |
| candidate_2 | 10 | 28.79 | 3.02 | 104.59 | 78.70 | 1 |
| candidate_3 | 10 | 33.72 | 4.77 | 92.58 | 73.20 | 0 |

## Paired effects

- `candidate_2` minus `candidate_1`: -5.48 chrf, 95% bootstrap CI `[-12.70, -1.11]`, n=10.
- `candidate_3` minus `candidate_1`: -0.55 chrf, 95% bootstrap CI `[-1.96, +0.72]`, n=10.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
