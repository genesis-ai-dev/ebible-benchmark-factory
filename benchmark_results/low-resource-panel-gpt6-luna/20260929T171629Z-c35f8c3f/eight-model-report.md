# Eight-model low-resource panel with GPT-6 Luna

The original, frontier, GPT-5.6 Luna, and GPT-6 Luna immutable runs passed strict cross-run identity checks for prompts, sources, references, retrieval indices, selections, and corpus hashes.

## Ranking at 10 approved examples

| Model | Mean chrF++ | Failures | Reported cost |
|---|---:|---:|---:|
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
| GPT-6 Luna − GPT-5.6 Luna | +0.47 `[-2.42, +3.77]` | lower bound > 0 | not passed |
| GPT-6 Luna − GPT-5.6 Luna | +0.47 `[-2.42, +3.77]` | lower bound > −2 | not passed |
| GPT-6 Luna − Claude Fable 5 | -1.88 `[-9.58, +6.23]` | lower bound > 0 | not passed |
| GPT-6 Luna − GPT-5.6 Terra | +0.69 `[-2.27, +4.26]` | lower bound > −2 | not passed |

## Matched GPT-6 Luna context curve

| k=0 | k=3 | k=10 | 3−0 (95% CI) | 10−3 (95% CI) |
|---:|---:|---:|---:|---:|
| 15.25 | 29.45 | 36.71 | +14.19 `[+6.96, +21.64]` | +7.26 `[+3.26, +11.82]` |

## Decision

GPT-6 Luna did not clear the upgrade screens. Keep GPT-5.6 Luna and the existing incumbents.

GPT-6 Luna calls were made months after the stored comparators. Exact pairing does not control provider or temporal drift.

GPT-6 Luna reported API cost: $0.0071; failures: 0 of 40 calls; format repairs: 1.
