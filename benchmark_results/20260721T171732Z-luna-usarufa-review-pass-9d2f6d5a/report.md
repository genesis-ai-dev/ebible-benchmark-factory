# Does a second-pass source verification improve GPT-5.6 Luna's frozen Usarufa drafts, and does a semantic checklist improve the review?

**Decision this benchmark informs:** Decide whether source-grounded draft verification merits fresh multilingual confirmation as a production workflow.

Primary outcome: paired mean sentence chrf; baseline arm: `baseline_rerun`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| baseline_rerun | 5 | 26.25 | 2.76 | 98.40 | 27.40 | 0 |
| blind_review | 5 | 27.52 | 3.95 | 94.91 | 27.00 | 0 |
| structured_review | 5 | 27.58 | 3.95 | 94.91 | 27.00 | 0 |

## Paired effects

- `blind_review` minus `baseline_rerun`: +1.27 chrf, 95% bootstrap CI `[-0.80, +3.34]`, n=5.
- `structured_review` minus `baseline_rerun`: +1.32 chrf, 95% bootstrap CI `[-0.67, +3.35]`, n=5.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
