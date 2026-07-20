# Across a diverse panel of underrepresented target languages, how do Claude Fable 5, Claude Sonnet 4.6, and Qwen 3.5 9B compare at ten approved examples, and what directional 0/3/10 context curve does each show?

**Decision this benchmark informs:** Choose which model to advance for low-resource translation and whether the 0/3/10 example curve warrants a larger confirmation run.

Primary outcome: paired mean sentence chrf; baseline arm: `qwen`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| fable | 3 | 46.04 | 13.35 | 72.22 | 65.00 | 0 |
| qwen | 3 | 9.71 | 1.09 | 136.11 | 110.00 | 1 |
| sonnet | 3 | 33.68 | 2.66 | 98.61 | 87.67 | 0 |

## Paired effects

- `fable` minus `qwen`: +36.33 chrf, 95% bootstrap CI `[+20.11, +49.05]`, n=3.
- `sonnet` minus `qwen`: +23.98 chrf, 95% bootstrap CI `[+15.35, +33.59]`, n=3.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
