# 14-model low-resource panel with GPT-6.1 Terra

All immutable runs passed strict cross-run identity checks for prompts, sources, references, retrieval indices, selections, and corpus hashes.

## Ranking at 10 approved examples

| Model | Mean chrF++ | Failures | Reported cost |
|---|---:|---:|---:|
| GPT-6.1 Sol | 41.51 | 0/24 | $0.1148 |
| GPT-6 Sol | 40.23 | 0/24 | $0.1137 |
| Claude Fable 5 | 38.10 | 2/24 | $0.7426 |
| GPT-6.1 Terra | 37.89 | 0/24 | $0.0675 |
| Claude Opus 5.5 | 37.88 | 0/24 | $0.2953 |
| GPT-6 Luna | 36.22 | 0/24 | $0.0056 |
| GPT-5.6 Luna | 35.75 | 0/24 | $0.0519 |
| GPT-5.6 Terra | 35.53 | 0/24 | $0.1475 |
| Claude Opus 4.8 | 35.35 | 0/24 | $0.3689 |
| Claude Sonnet 5.5 | 33.35 | 0/24 | $0.1492 |
| Kimi K3 | 33.01 | 0/24 | $0.2256 |
| Claude Sonnet 4.6 | 29.55 | 3/24 | $0.2146 |
| Mercury 3 | 28.01 | 1/24 | $0.0048 |
| Qwen 3.5 9B | 18.79 | 7/24 | $0.0062 |

## Predeclared decision screens

| Screen | chrF++ effect (95% CI) | Rule | Result |
|---|---:|---|---|
| GPT-6.1 Terra − GPT-5.6 Luna | +2.14 `[-0.58, +5.23]` | lower bound > 0 | not passed |
| GPT-6.1 Terra − GPT-5.6 Luna | +2.14 `[-0.58, +5.23]` | lower bound > −2 | passed |
| GPT-6.1 Terra − Claude Fable 5 | -0.21 `[-8.22, +7.16]` | lower bound > 0 | not passed |
| GPT-6.1 Terra − GPT-5.6 Terra | +2.36 `[-1.79, +7.46]` | lower bound > −2 | passed |

## Matched GPT-6.1 Terra context curve

| k=0 | k=3 | k=10 | 3−0 (95% CI) | 10−3 (95% CI) |
|---:|---:|---:|---:|---:|
| 18.57 | 30.61 | 36.19 | +12.04 `[+4.46, +22.08]` | +5.58 `[-0.32, +11.80]` |

## Decision

GPT-6.1 Terra did not clearly beat GPT-5.6 Luna but stayed within the −2 chrF margin; choose between them on price.

GPT-6.1 Terra calls were made after the stored comparators. Exact pairing does not control provider or temporal drift.

GPT-6.1 Terra reasoning effort: none. Reported API cost: $0.0859; failures: 0 of 40 calls; format repairs: 0.
