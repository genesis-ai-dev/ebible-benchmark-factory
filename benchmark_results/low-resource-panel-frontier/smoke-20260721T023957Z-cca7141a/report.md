# On the exact frozen eight-language panel, do Claude Opus 4.8, Kimi K3, or GPT-5.6 Terra outperform the incumbent Claude Fable 5 result at ten approved examples, and what directional 0/3/10 context curve does each new model show?

**Decision this benchmark informs:** Choose whether any exact new model should replace Fable for low-resource translation and whether its economical prompt setting should receive a larger confirmation run.

Primary outcome: paired mean sentence chrf; baseline arm: `terra56`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| kimi_k3 | 3 | 31.91 | 5.22 | 87.50 | 83.67 | 0 |
| opus48 | 3 | 38.80 | 6.63 | 81.94 | 75.67 | 0 |
| terra56 | 3 | 38.10 | 5.96 | 80.56 | 73.33 | 0 |

## Paired effects

- `kimi_k3` minus `terra56`: -6.18 chrf, 95% bootstrap CI `[-14.43, -1.69]`, n=3.
- `opus48` minus `terra56`: +0.71 chrf, 95% bootstrap CI `[-2.54, +4.63]`, n=3.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
