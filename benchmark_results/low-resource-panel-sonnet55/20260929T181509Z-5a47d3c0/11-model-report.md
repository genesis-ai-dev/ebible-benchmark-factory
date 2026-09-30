# 11-model low-resource panel with Claude Sonnet 5.5

All immutable runs passed strict cross-run identity checks for prompts, sources, references, retrieval indices, selections, and corpus hashes.

## Ranking at 10 approved examples

| Model | Mean chrF++ | Failures | Reported cost |
|---|---:|---:|---:|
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
| Claude Sonnet 5.5 − GPT-5.6 Luna | -2.40 `[-5.68, +0.55]` | lower bound > 0 | not passed |
| Claude Sonnet 5.5 − GPT-5.6 Luna | -2.40 `[-5.68, +0.55]` | lower bound > −2 | not passed |
| Claude Sonnet 5.5 − Claude Fable 5 | -4.75 `[-14.63, +4.96]` | lower bound > 0 | not passed |
| Claude Sonnet 5.5 − GPT-5.6 Terra | -2.18 `[-5.43, +1.29]` | lower bound > −2 | not passed |

## Matched Claude Sonnet 5.5 context curve

| k=0 | k=3 | k=10 | 3−0 (95% CI) | 10−3 (95% CI) |
|---:|---:|---:|---:|---:|
| 15.95 | 24.49 | 29.57 | +8.54 `[+3.96, +13.53]` | +5.08 `[+1.01, +8.55]` |

## Decision

Claude Sonnet 5.5 did not clear the upgrade screens. Keep GPT-5.6 Luna and the existing incumbents.

Claude Sonnet 5.5 calls were made after the stored comparators. Exact pairing does not control provider or temporal drift.

Claude Sonnet 5.5 reasoning effort: low. Reported API cost: $0.1935; failures: 0 of 40 calls; format repairs: 0.
