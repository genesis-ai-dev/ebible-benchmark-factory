# Six-model low-resource panel extension

The old and new immutable runs passed strict equality checks for all 40 condition units, prompts, sources, references, retrieval indices, selection hashes, and corpus hashes.

## Six-model ranking at 10 approved examples

| Model | Mean chrF++ | Failures | Reported cost |
|---|---:|---:|---:|
| Claude Fable 5 | 38.10 | 2/24 | $0.7426 |
| GPT-5.6 Terra | 35.53 | 0/24 | $0.1475 |
| Claude Opus 4.8 | 35.35 | 0/24 | $0.3689 |
| Kimi K3 | 33.01 | 0/24 | $0.2256 |
| Claude Sonnet 4.6 | 29.55 | 3/24 | $0.2146 |
| Qwen 3.5 9B | 18.79 | 7/24 | $0.0062 |

## Predeclared challenger comparisons against Fable

| Challenger − Fable | chrF++ effect (95% CI) | Holm p |
|---|---:|---:|
| Claude Opus 4.8 − Claude Fable 5 | -2.75 `[-10.32, +4.87]` | 0.9226 |
| Kimi K3 − Claude Fable 5 | -5.09 `[-14.11, +3.52]` | 0.7833 |
| GPT-5.6 Terra − Claude Fable 5 | -2.57 `[-11.64, +6.69]` | 0.9226 |

## Matched 0 / 3 / 10 anchor curve

| Model | k=0 | k=3 | k=10 | 3−0 (95% CI) | 10−3 (95% CI) |
|---|---:|---:|---:|---:|---:|
| Claude Fable 5 | 25.56 | 34.35 | 34.18 | +8.80 `[+0.93, +15.61]` | -0.17 `[-10.85, +9.26]` |
| GPT-5.6 Terra | 15.95 | 30.15 | 33.49 | +14.20 `[+8.83, +20.13]` | +3.34 `[+1.92, +4.82]` |
| Claude Opus 4.8 | 16.81 | 32.29 | 30.99 | +15.48 `[+7.91, +23.77]` | -1.31 `[-5.63, +2.91]` |
| Kimi K3 | 9.78 | 23.23 | 28.03 | +13.45 `[+6.98, +19.97]` | +4.81 `[+2.96, +7.02]` |
| Claude Sonnet 4.6 | 6.96 | 23.11 | 27.58 | +16.15 `[+8.80, +22.51]` | +4.47 `[+1.73, +7.71]` |
| Qwen 3.5 9B | 6.41 | 16.93 | 16.39 | +10.52 `[+1.19, +18.49]` | -0.53 `[-13.53, +11.78]` |

## Decision

No exact new model resolved above Claude Fable 5 under the frozen incumbent-comparison rule. Retain Fable as the panel incumbent while treating close rankings as unresolved.

The challenger calls were made after the incumbent calls. Although the verses and prompts are exactly paired, provider and temporal drift are not controlled contemporaneously. Confirm any winner on a new language panel before broad policy.

Combined reported API cost: $2.3701; failures: 24 of 240 calls.
