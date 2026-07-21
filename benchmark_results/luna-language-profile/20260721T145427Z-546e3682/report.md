# How capable is GPT-5.6 Luna with 20 approved examples across languages spanning sparse, moderate, and broad written-resource tiers, and which languages show operational or quality failures?

**Decision this benchmark informs:** Decide whether Luna with 20 retrieved gold examples is robust enough across resource tiers to advance, and identify language/script conditions requiring targeted follow-up.

Primary outcome: paired mean sentence chrf; baseline arm: `luna56`.

| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |
|---|---:|---:|---:|---:|---:|---:|
| luna56 | 100 | 47.79 | 19.18 | 69.78 | 30.34 | 0 |

## Paired effects


## Interpretation

Interpret the effect size and interval against the decision threshold in the research plan. Do not infer equivalence merely because an interval crosses zero.
