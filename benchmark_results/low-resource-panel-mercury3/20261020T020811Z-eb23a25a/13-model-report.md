# 13-model low-resource panel with Mercury 3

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
| Mercury 3 | 28.01 | 1/24 | $0.0048 |
| Qwen 3.5 9B | 18.79 | 7/24 | $0.0062 |

## Predeclared decision screens

| Screen | chrF++ effect (95% CI) | Rule | Result |
|---|---:|---|---|
| Mercury 3 − GPT-5.6 Luna | -7.74 `[-14.13, -3.09]` | lower bound > 0 | not passed |
| Mercury 3 − GPT-5.6 Luna | -7.74 `[-14.13, -3.09]` | lower bound > −2 | not passed |
| Mercury 3 − Claude Fable 5 | -10.08 `[-19.32, -0.75]` | lower bound > 0 | not passed |
| Mercury 3 − GPT-5.6 Terra | -7.52 `[-14.06, -1.48]` | lower bound > −2 | not passed |

## Matched Mercury 3 context curve

| k=0 | k=3 | k=10 | 3−0 (95% CI) | 10−3 (95% CI) |
|---:|---:|---:|---:|---:|
| 11.53 | 22.78 | 23.07 | +11.26 `[+5.99, +17.23]` | +0.29 `[-9.87, +8.44]` |

## Decision

Mercury 3 did not clear the upgrade screens. Keep GPT-5.6 Luna and the existing incumbents.

Mercury 3 calls were made after the stored comparators. Exact pairing does not control provider or temporal drift.

Mercury 3 reasoning effort: none. Reported API cost: $0.0060; failures: 1 of 40 calls; format repairs: 0.
