# GPT-5.6 Luna cardinality result

All three counts use the same 24 verses, with languages weighted equally and each lower-count retrieval nested inside the next.

## Quality and execution

| Gold examples | Mean chrF++ | Failures | Mean prompt tokens | Reported cost |
|---:|---:|---:|---:|---:|
| 10 | 34.87 | 0/24 | 1557 | $0.0529 |
| 15 | 35.51 | 0/24 | 2280 | $0.0665 |
| 20 | 38.33 | 0/24 | 3035 | $0.0763 |

## Predeclared adjacent-count effects

| Contrast | chrF++ effect (95% CI) | Holm p | Resolved increase? |
|---|---:|---:|---|
| 15 − 10 | +0.64 `[-1.95, +3.13]` | 0.6123 | no |
| 20 − 15 | +2.82 `[-1.07, +6.62]` | 0.3020 | no |

## Secondary total effect

Twenty minus ten examples was +3.46 chrF++ `[+0.31, +6.45]`.

## Decision

Neither adjacent increase resolved under the frozen rule. Retain 10 Luna examples; additional context may help, but this run did not support paying for it as a default.

Reported API cost: $0.1958; failures: 0 of 72 calls; format repairs: 12.

## Post-hoc no-format-repair sensitivity

Across 19 complete paired units, 15−10 was +0.55 `[-2.21, +3.13]` and 20−15 was +2.04 `[-1.53, +5.58]`.

This diagnostic does not replace intent-to-treat.
