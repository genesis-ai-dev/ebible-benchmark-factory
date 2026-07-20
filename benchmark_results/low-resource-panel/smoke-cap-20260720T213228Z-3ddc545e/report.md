# Across a diverse panel of underrepresented target languages, how do Claude Fable 5, Claude Sonnet 4.6, and Qwen 3.5 9B compare at ten approved examples, and what directional 0/3/10 context curve does each show?

**Decision this benchmark informs:** Choose which model to advance for low-resource translation and whether the 0/3/10 example curve warrants a larger confirmation run.

Primary outcome: paired mean sentence chrf; baseline arm: `qwen`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| fable | 3 | 0.00 | 0.00 | 200.00 | 125.00 | 3 |
| qwen | 3 | 0.03 | 0.36 | 170.83 | 124.67 | 2 |
| sonnet | 3 | 0.00 | 0.00 | 200.00 | 125.00 | 3 |

## Paired effects

- `fable` minus `qwen`: -0.03 chrf, 95% bootstrap CI `[-0.09, +0.00]`, n=3.
- `sonnet` minus `qwen`: -0.03 chrf, 95% bootstrap CI `[-0.09, +0.00]`, n=3.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
