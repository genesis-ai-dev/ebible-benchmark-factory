# 13-model low-resource panel with Claude Haiku 5.5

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
| Claude Haiku 5.5 | 25.62 | 0/24 | $0.0073 |
| Qwen 3.5 9B | 18.79 | 7/24 | $0.0062 |

## Predeclared decision screens

| Screen | chrF++ effect (95% CI) | Rule | Result |
|---|---:|---|---|
| Claude Haiku 5.5 − GPT-5.6 Luna | -10.13 `[-15.42, -5.26]` | lower bound > 0 | not passed |
| Claude Haiku 5.5 − GPT-5.6 Luna | -10.13 `[-15.42, -5.26]` | lower bound > −2 | not passed |
| Claude Haiku 5.5 − Claude Fable 5 | -12.47 `[-22.68, -1.68]` | lower bound > 0 | not passed |
| Claude Haiku 5.5 − GPT-5.6 Terra | -9.91 `[-14.14, -5.45]` | lower bound > −2 | not passed |

## Matched Claude Haiku 5.5 context curve

| k=0 | k=3 | k=10 | 3−0 (95% CI) | 10−3 (95% CI) |
|---:|---:|---:|---:|---:|
| 0.95 | 17.22 | 23.59 | +16.27 `[+10.68, +21.30]` | +6.37 `[+3.07, +11.40]` |

## Decision

Claude Haiku 5.5 did not clear the upgrade screens. Keep GPT-5.6 Luna and the existing incumbents.

Claude Haiku 5.5 calls were made after the stored comparators. Exact pairing does not control provider or temporal drift.

Claude Haiku 5.5 reasoning effort: low. Reported API cost: $0.0141; failures: 8 of 40 calls; format repairs: 0.
