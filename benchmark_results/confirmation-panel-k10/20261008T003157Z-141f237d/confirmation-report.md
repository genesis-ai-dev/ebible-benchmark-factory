# Confirmation panel: 20 languages x 5 held-out verses, 10 examples, temperature 0

| Rank | Model | chrF++ | 95% CI | Failures | Cost / 100 verses | Latency median | p90 |
|---:|---|---:|---|---:|---:|---:|---:|
| 1 | Claude Fable 5.1 | 56.04 | [47.88, 64.63] | 0/100 | $2.450 | 5.6 s | 9.2 s |
| 2 | GPT-6.1 Sol | 50.90 | [43.83, 58.46] | 0/100 | $0.356 | 2.6 s | 4.9 s |
| 3 | Gemini 3.8 Flash | 47.91 | [41.62, 54.28] | 0/100 | $0.204 | 2.5 s | 6.7 s |
| 4 | GPT-5.6 Luna (Aquilla default) | 44.48 | [38.04, 51.27] | 0/100 | $0.036 | 1.4 s | 2.4 s |
| 5 | GPT-6 Luna | 44.17 | [38.15, 50.36] | 0/100 | $0.017 | 1.5 s | 3.1 s |

## Paired differences (hierarchical bootstrap, 95% CI)

| Contrast | chrF++ | 95% CI |
|---|---:|---|
| fable51 - sol61 | +5.14 | [+2.42, +8.39] |
| fable51 - gemini38 | +8.13 | [+4.81, +12.26] |
| fable51 - luna56 | +11.56 | [+8.15, +15.87] |
| fable51 - luna6 | +11.87 | [+7.76, +16.97] |
| sol61 - gemini38 | +2.99 | [-0.04, +6.21] |
| sol61 - luna56 | +6.42 | [+3.79, +9.41] |
| sol61 - luna6 | +6.74 | [+3.82, +10.21] |
| gemini38 - luna56 | +3.43 | [+0.50, +6.16] |
| gemini38 - luna6 | +3.74 | [+1.00, +6.75] |
| luna56 - luna6 | +0.31 | [-1.64, +2.35] |

## By written-resource tier (equal-language mean)

| Tier | fable51 | sol61 | gemini38 | luna56 | luna6 |
|---|---:|---:|---:|---:|---:|
| sparse | 41.11 | 38.87 | 37.73 | 32.47 | 33.12 |
| moderate | 63.30 | 58.15 | 54.66 | 53.92 | 52.69 |
| broad | 68.69 | 59.69 | 54.73 | 51.05 | 50.36 |
