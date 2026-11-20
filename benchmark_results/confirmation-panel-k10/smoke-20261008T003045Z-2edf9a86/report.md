# On a larger held-out panel (20 languages x 5 verses, 10 approved examples, temperature 0), how do the leading candidate models compare with Aquilla's current default, GPT-5.6 Luna?

**Decision this benchmark informs:** Recommend Aquilla's default translation model on evidence with roughly four times the verse count of the eight-language screening panel.

Primary outcome: paired mean sentence chrf; baseline arm: `luna56`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| fable51 | 1 | 76.35 | 37.51 | 41.67 | 17.00 | 0 |
| gemini38 | 1 | 70.92 | 26.78 | 50.00 | 19.00 | 0 |
| luna56 | 1 | 75.03 | 24.97 | 50.00 | 19.00 | 0 |
| luna6 | 1 | 56.74 | 8.93 | 66.67 | 26.00 | 0 |
| sol61 | 1 | 72.44 | 27.82 | 50.00 | 22.00 | 0 |

## Paired effects

- `fable51` minus `luna56`: inference unavailable with n=1 paired unit; at least two are required.
- `gemini38` minus `luna56`: inference unavailable with n=1 paired unit; at least two are required.
- `luna6` minus `luna56`: inference unavailable with n=1 paired unit; at least two are required.
- `sol61` minus `luna56`: inference unavailable with n=1 paired unit; at least two are required.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
