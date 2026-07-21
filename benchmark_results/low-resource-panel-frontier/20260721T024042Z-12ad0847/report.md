# On the exact frozen eight-language panel, do Claude Opus 4.8, Kimi K3, or GPT-5.6 Terra outperform the incumbent Claude Fable 5 result at ten approved examples, and what directional 0/3/10 context curve does each new model show?

**Decision this benchmark informs:** Choose whether any exact new model should replace Fable for low-resource translation and whether its economical prompt setting should receive a larger confirmation run.

Primary outcome: paired mean sentence chrf; baseline arm: `terra56`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| kimi_k3 | 40 | 26.41 | 4.17 | 105.80 | 52.62 | 2 |
| opus48 | 40 | 31.03 | 5.89 | 99.81 | 47.92 | 0 |
| terra56 | 40 | 30.54 | 5.00 | 97.01 | 47.50 | 0 |

## Paired effects

- `kimi_k3` minus `terra56`: -4.13 chrf, 95% bootstrap CI `[-6.44, -1.84]`, n=40.
- `opus48` minus `terra56`: +0.49 chrf, 95% bootstrap CI `[-2.13, +3.03]`, n=40.

## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
