# On a larger held-out panel (20 languages x 5 verses, 10 approved examples, temperature 0), how do the leading candidate models compare with Aquilla's current default, GPT-5.6 Luna?

**Decision this benchmark informs:** Recommend Aquilla's default translation model on evidence with roughly four times the verse count of the eight-language screening panel.

Primary outcome: paired mean sentence chrf; baseline arm: `fable51`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| fable51 | 100 | 56.04 | 25.61 | 68.30 | 29.86 | 0 |

## Paired effects


## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
