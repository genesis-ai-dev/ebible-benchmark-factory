# On a larger held-out panel (20 languages x 5 verses, 10 approved examples, temperature 0), how do the leading candidate models compare with Aquilla's current default, GPT-5.6 Luna?

**Decision this benchmark informs:** Recommend Aquilla's default translation model on evidence with roughly four times the verse count of the eight-language screening panel.

Primary outcome: paired mean sentence chrf; baseline arm: `luna56`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| gemini38 | 100 | 47.91 | 15.59 | 78.62 | 34.29 | 0 |
| luna56 | 100 | 44.48 | 14.78 | 79.33 | 36.09 | 0 |
| luna6 | 100 | 44.17 | 14.01 | 79.85 | 35.92 | 0 |
| sol61 | 100 | 50.90 | 18.86 | 72.87 | 31.85 | 0 |

## Paired effects

- `gemini38` minus `luna56`: +3.43 chrf, 95% bootstrap CI `[+1.31, +5.47]`, n=100.
- `luna6` minus `luna56`: -0.31 chrf, 95% bootstrap CI `[-1.76, +1.09]`, n=100.
- `sol61` minus `luna56`: +6.42 chrf, 95% bootstrap CI `[+4.41, +8.52]`, n=100.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
