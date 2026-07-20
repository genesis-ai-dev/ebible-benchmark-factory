# Across a diverse panel of underrepresented target languages, how do Claude Fable 5, Claude Sonnet 4.6, and Qwen 3.5 9B compare at ten approved examples, and what directional 0/3/10 context curve does each show?

**Decision this benchmark informs:** Choose which model to advance for low-resource translation and whether the 0/3/10 example curve warrants a larger confirmation run.

Primary outcome: paired mean sentence chrf; baseline arm: `qwen`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| fable | 40 | 34.84 | 7.97 | 96.86 | 42.60 | 3 |
| qwen | 40 | 15.94 | 2.31 | 137.72 | 57.30 | 11 |
| sonnet | 40 | 23.75 | 4.30 | 115.66 | 50.55 | 8 |

## Paired effects

- `fable` minus `qwen`: +18.90 chrf, 95% bootstrap CI `[+12.56, +25.41]`, n=40.
- `sonnet` minus `qwen`: +7.80 chrf, 95% bootstrap CI `[+2.91, +13.10]`, n=40.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
