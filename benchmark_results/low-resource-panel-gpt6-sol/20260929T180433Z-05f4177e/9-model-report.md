# 9-model low-resource panel with GPT-6 Sol

All immutable runs passed strict cross-run identity checks for prompts, sources, references, retrieval indices, selections, and corpus hashes.

## Ranking at 10 approved examples

| Model | Mean chrF++ | Failures | Reported cost |
|---|---:|---:|---:|
| GPT-6 Sol | 40.23 | 0/24 | $0.1137 |
| Claude Fable 5 | 38.10 | 2/24 | $0.7426 |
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
| GPT-6 Sol − GPT-5.6 Luna | +4.48 `[+0.83, +8.46]` | lower bound > 0 | passed |
| GPT-6 Sol − GPT-5.6 Luna | +4.48 `[+0.83, +8.46]` | lower bound > −2 | passed |
| GPT-6 Sol − Claude Fable 5 | +2.13 `[-7.26, +10.97]` | lower bound > 0 | not passed |
| GPT-6 Sol − GPT-5.6 Terra | +4.70 `[+0.75, +10.23]` | lower bound > −2 | passed |

## Matched GPT-6 Sol context curve

| k=0 | k=3 | k=10 | 3−0 (95% CI) | 10−3 (95% CI) |
|---:|---:|---:|---:|---:|
| 19.89 | 34.70 | 36.68 | +14.81 `[+8.81, +21.14]` | +1.98 `[-1.07, +5.11]` |

## Decision

GPT-6 Sol beat GPT-5.6 Luna with an interval above zero. Weigh it against 5.6 Luna on price, then confirm on new languages.

GPT-6 Sol calls were made after the stored comparators. Exact pairing does not control provider or temporal drift.

GPT-6 Sol reasoning effort: none. Reported API cost: $0.1444; failures: 0 of 40 calls; format repairs: 0.
