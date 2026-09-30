# 12-model low-resource panel with GPT-6.1 Sol

All immutable runs passed strict cross-run identity checks for prompts, sources, references, retrieval indices, selections, and corpus hashes.

## Ranking at 10 approved examples

| Model | Mean chrF++ | Failures | Reported cost |
|---|---:|---:|---:|
| GPT-6.1 Sol | 41.51 | 0/24 | $0.1148 |
| GPT-6 Sol | 40.23 | 0/24 | $0.1137 |
| Claude Fable 5 | 38.10 | 2/24 | $0.7426 |
| Claude Opus 5.5 | 37.88 | 0/24 | $0.2953 |
| GPT-6 Luna | 36.22 | 0/24 | $0.0056 |
| GPT-5.6 Luna | 35.75 | 0/24 | $0.0519 |
| GPT-5.6 Terra | 35.53 | 0/24 | $0.1475 |
| Claude Opus 4.8 | 35.35 | 0/24 | $0.3689 |
| Claude Sonnet 5.5 | 33.35 | 0/24 | $0.1492 |
| Kimi K3 | 33.01 | 0/24 | $0.2256 |
| Claude Sonnet 4.6 | 29.55 | 3/24 | $0.2146 |
| Qwen 3.5 9B | 18.79 | 7/24 | $0.0062 |

## Predeclared decision screens

| Screen | chrF++ effect (95% CI) | Rule | Result |
|---|---:|---|---|
| GPT-6.1 Sol − GPT-5.6 Luna | +5.76 `[+2.06, +9.48]` | lower bound > 0 | passed |
| GPT-6.1 Sol − GPT-5.6 Luna | +5.76 `[+2.06, +9.48]` | lower bound > −2 | passed |
| GPT-6.1 Sol − Claude Fable 5 | +3.41 `[-6.63, +13.10]` | lower bound > 0 | not passed |
| GPT-6.1 Sol − GPT-5.6 Terra | +5.98 `[+2.54, +10.21]` | lower bound > −2 | passed |

## Matched GPT-6.1 Sol context curve

| k=0 | k=3 | k=10 | 3−0 (95% CI) | 10−3 (95% CI) |
|---:|---:|---:|---:|---:|
| 14.50 | 32.25 | 38.11 | +17.74 `[+8.25, +26.67]` | +5.86 `[-0.18, +14.22]` |

## Decision

GPT-6.1 Sol beat GPT-5.6 Luna with an interval above zero. Weigh it against 5.6 Luna on price, then confirm on new languages.

GPT-6.1 Sol calls were made after the stored comparators. Exact pairing does not control provider or temporal drift.

GPT-6.1 Sol reasoning effort: low. Reported API cost: $0.1772; failures: 4 of 40 calls; format repairs: 0.
