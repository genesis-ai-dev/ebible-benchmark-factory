# Seven-model low-resource panel with GPT-5.6 Luna

The original, frontier, and Luna immutable runs passed strict cross-run identity checks for prompts, sources, references, retrieval indices, selections, and corpus hashes.

## Seven-model ranking at 10 approved examples

| Model | Mean chrF++ | Failures | Reported cost |
|---|---:|---:|---:|
| Claude Fable 5 | 38.10 | 2/24 | $0.7426 |
| GPT-5.6 Luna | 35.75 | 0/24 | $0.0519 |
| GPT-5.6 Terra | 35.53 | 0/24 | $0.1475 |
| Claude Opus 4.8 | 35.35 | 0/24 | $0.3689 |
| Kimi K3 | 33.01 | 0/24 | $0.2256 |
| Claude Sonnet 4.6 | 29.55 | 3/24 | $0.2146 |
| Qwen 3.5 9B | 18.79 | 7/24 | $0.0062 |

## Predeclared decision screens

| Screen | chrF++ effect (95% CI) | Rule | Result |
|---|---:|---|---|
| Luna − Fable | -2.35 `[-9.81, +5.36]` | lower bound > 0 | not passed |
| Luna − Terra | +0.22 `[-2.87, +3.57]` | lower bound > −2 | not passed |

## Post-hoc no-format-repair sensitivity

| Contrast | Paired verses | chrF++ effect (95% CI) |
|---|---:|---:|
| Luna − Fable | 20 | +0.82 `[-8.85, +11.98]` |
| Luna − Terra | 20 | +0.07 `[-3.23, +3.58]` |

This diagnostic excludes four Luna outputs whose missing wrapper tag was repaired locally; it does not replace intent-to-treat.

## Matched Luna context curve

| k=0 | k=3 | k=10 | 3−0 (95% CI) | 10−3 (95% CI) |
|---:|---:|---:|---:|---:|
| 14.76 | 29.38 | 34.60 | +14.62 `[+8.21, +21.98]` | +5.22 `[+1.08, +9.29]` |

## Decision

Luna did not clear either predeclared screen. Retain Fable as quality incumbent and Terra as the economical confirmation candidate.

Luna calls were made after the stored comparators. Exact pairing does not control provider or temporal drift; confirm a replacement with models run together on newly selected languages.

Luna reported API cost: $0.0687; failures: 0 of 40 calls.
