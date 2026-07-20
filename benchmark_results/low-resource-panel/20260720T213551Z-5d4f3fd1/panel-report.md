# Low-resource multilingual panel result

This is a budgeted screen. The inferential unit is the language, and every macro mean weights the eight panel languages equally.

## Primary model comparison at 10 examples

| Model | Mean chrF++ | Failures | Reported cost |
|---|---:|---:|---:|
| Claude Fable 5 | 38.10 | 2/24 | $0.7426 |
| Claude Sonnet 4.6 | 29.55 | 3/24 | $0.2146 |
| Qwen 3.5 9B | 18.79 | 7/24 | $0.0062 |

Each model receives the same three k=10 verses in every language.

## Matched anchor context curve

| Model | 0 examples chrF (failures) | 3 examples chrF (failures) | 10 examples chrF (failures) | 3−0 (95% CI) | 10−3 (95% CI) |
|---|---:|---:|---:|---:|---:|
| Claude Fable 5 | 25.56 (0/8) | 34.35 (1/8) | 34.18 (1/8) | +8.80 `[+1.09, +15.52]` | -0.17 `[-10.83, +9.20]` |
| Claude Sonnet 4.6 | 6.96 (4/8) | 23.11 (1/8) | 27.58 (1/8) | +16.15 `[+8.82, +22.44]` | +4.47 `[+1.73, +7.68]` |
| Qwen 3.5 9B | 6.41 (2/8) | 16.93 (2/8) | 16.39 (3/8) | +10.52 `[+1.30, +18.51]` | -0.53 `[-13.53, +11.69]` |

Every value in this table uses the same one anchor verse per language. The primary k=10 comparison above additionally uses two independent verses per language.

## Pairwise model effects at 10 examples

| Contrast | chrF effect (95% CI) | Holm-adjusted p |
|---|---:|---:|
| Claude Fable 5 − Claude Sonnet 4.6 | +8.54 `[+2.94, +15.02]` | 0.0033 |
| Claude Fable 5 − Qwen 3.5 9B | +19.30 `[+6.23, +33.66]` | 0.0058 |
| Claude Sonnet 4.6 − Qwen 3.5 9B | +10.76 `[+1.48, +21.28]` | 0.0212 |

## Post-hoc successful-output sensitivity at 10 examples

| Contrast | Successful pairs | chrF effect (95% CI) |
|---|---:|---:|
| Claude Fable 5 − Claude Sonnet 4.6 | 21 | +7.64 `[+1.61, +14.29]` |
| Claude Fable 5 − Qwen 3.5 9B | 16 | +13.83 `[+4.55, +24.14]` |
| Claude Sonnet 4.6 − Qwen 3.5 9B | 16 | +6.43 `[+1.03, +11.77]` |

This post-hoc diagnostic excludes a verse if either model failed; the primary intent-to-treat analysis above retains failures as zero.

## Post-hoc successful-triplet context sensitivity

| Model | Complete languages | 3−0 (95% CI) | 10−3 (95% CI) |
|---|---:|---:|---:|
| Claude Fable 5 | 6 | +13.26 `[+6.86, +17.81]` | +1.08 `[-0.68, +2.74]` |
| Claude Sonnet 4.6 | 4 | +14.98 `[+5.66, +23.53]` | +6.11 `[+0.94, +11.72]` |
| Qwen 3.5 9B | 4 | +13.39 `[+7.65, +19.01]` | +5.69 `[-1.54, +14.24]` |

This diagnostic retains only languages with successful outputs at all three counts. It is vulnerable to selection bias and does not replace the intent-to-treat context curve.

## Expected-script compliance at 10 examples

| Model | aii | lif | gaq |
|---|---:|---:|---:|
| Claude Fable 5 | 100% | 100% | 100% |
| Claude Sonnet 4.6 | 100% | 100% | 100% |
| Qwen 3.5 9B | 67% | 67% | 100% |

## Decision status

Claude Fable 5 is the resolved panel winner at 10 examples. Confirm on a new panel before making a universal model policy.

For Claude Fable 5, three examples resolved above zero, but ten did not resolve above three. Three is the best-supported economical setting in this screen; this design cannot establish equivalence or a true optimum.

Reported API cost: $1.3569; failures: 22 of 120 calls.

This screen can identify large, consistent differences. Small or language-dependent differences require a new confirmation panel.
