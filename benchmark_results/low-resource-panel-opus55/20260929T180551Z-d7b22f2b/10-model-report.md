# 10-model low-resource panel with Claude Opus 5.5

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
| Kimi K3 | 33.01 | 0/24 | $0.2256 |
| Claude Sonnet 4.6 | 29.55 | 3/24 | $0.2146 |
| Qwen 3.5 9B | 18.79 | 7/24 | $0.0062 |

## Predeclared decision screens

| Screen | chrF++ effect (95% CI) | Rule | Result |
|---|---:|---|---|
| Claude Opus 5.5 − GPT-5.6 Luna | +2.14 `[-0.69, +5.01]` | lower bound > 0 | not passed |
| Claude Opus 5.5 − GPT-5.6 Luna | +2.14 `[-0.69, +5.01]` | lower bound > −2 | passed |
| Claude Opus 5.5 − Claude Fable 5 | -0.21 `[-8.88, +8.29]` | lower bound > 0 | not passed |
| Claude Opus 5.5 − GPT-5.6 Terra | +2.36 `[-0.55, +5.56]` | lower bound > −2 | passed |

## Matched Claude Opus 5.5 context curve

| k=0 | k=3 | k=10 | 3−0 (95% CI) | 10−3 (95% CI) |
|---:|---:|---:|---:|---:|
| 11.14 | 32.82 | 33.35 | +21.68 `[+14.51, +28.68]` | +0.53 `[-1.45, +2.04]` |

## Decision

Claude Opus 5.5 did not clearly beat GPT-5.6 Luna but stayed within the −2 chrF margin; choose between them on price.

Claude Opus 5.5 calls were made after the stored comparators. Exact pairing does not control provider or temporal drift.

Claude Opus 5.5 reasoning effort: low. Reported API cost: $0.4175; failures: 3 of 40 calls; format repairs: 0.
