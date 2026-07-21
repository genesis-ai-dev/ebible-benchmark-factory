# Low-resource multilingual panel result

This is a budgeted screen. The inferential unit is the language, and every macro mean weights the eight panel languages equally.

## Primary model comparison at 10 examples

| Model | Mean chrF++ | Failures | Reported cost |
|---|---:|---:|---:|
| Claude Opus 4.8 | 35.35 | 0/24 | $0.3689 |
| Kimi K3 | 33.01 | 0/24 | $0.2256 |
| GPT-5.6 Terra | 35.53 | 0/24 | $0.1475 |

Each model receives the same three k=10 verses in every language.

## Matched anchor context curve

| Model | 0 examples chrF (failures) | 3 examples chrF (failures) | 10 examples chrF (failures) | 3−0 (95% CI) | 10−3 (95% CI) |
|---|---:|---:|---:|---:|---:|
| Claude Opus 4.8 | 16.81 (0/8) | 32.29 (0/8) | 30.99 (0/8) | +15.48 `[+7.95, +24.12]` | -1.31 `[-5.63, +3.02]` |
| Kimi K3 | 9.78 (2/8) | 23.23 (0/8) | 28.03 (0/8) | +13.45 `[+6.91, +19.97]` | +4.81 `[+2.96, +6.95]` |
| GPT-5.6 Terra | 15.95 (0/8) | 30.15 (0/8) | 33.49 (0/8) | +14.20 `[+8.82, +20.16]` | +3.34 `[+1.92, +4.81]` |

Every value in this table uses the same one anchor verse per language. The primary k=10 comparison above additionally uses two independent verses per language.

## Pairwise model effects at 10 examples

| Contrast | chrF effect (95% CI) | Holm-adjusted p |
|---|---:|---:|
| Claude Opus 4.8 − Kimi K3 | +2.34 `[-1.19, +5.65]` | 0.5523 |
| Claude Opus 4.8 − GPT-5.6 Terra | -0.18 `[-4.11, +3.81]` | 0.9352 |
| Kimi K3 − GPT-5.6 Terra | -2.52 `[-5.86, +1.26]` | 0.5523 |

## Post-hoc successful-output sensitivity at 10 examples

| Contrast | Successful pairs | chrF effect (95% CI) |
|---|---:|---:|
| Claude Opus 4.8 − Kimi K3 | 24 | +2.34 `[-1.23, +5.71]` |
| Claude Opus 4.8 − GPT-5.6 Terra | 24 | -0.18 `[-4.14, +3.88]` |
| Kimi K3 − GPT-5.6 Terra | 24 | -2.52 `[-5.88, +1.25]` |

This post-hoc diagnostic excludes a verse if either model failed; the primary intent-to-treat analysis above retains failures as zero.

## Post-hoc successful-triplet context sensitivity

| Model | Complete languages | 3−0 (95% CI) | 10−3 (95% CI) |
|---|---:|---:|---:|
| Claude Opus 4.8 | 8 | +15.48 `[+7.89, +24.08]` | -1.31 `[-5.63, +3.03]` |
| Kimi K3 | 6 | +10.52 `[+3.84, +17.90]` | +3.75 `[+2.38, +5.20]` |
| GPT-5.6 Terra | 8 | +14.20 `[+8.78, +20.36]` | +3.34 `[+1.91, +4.81]` |

This diagnostic retains only languages with successful outputs at all three counts. It is vulnerable to selection bias and does not replace the intent-to-treat context curve.

## Expected-script compliance at 10 examples

| Model | aii | lif | gaq |
|---|---:|---:|---:|
| Claude Opus 4.8 | 100% | 100% | 100% |
| Kimi K3 | 100% | 100% | 100% |
| GPT-5.6 Terra | 100% | 100% | 100% |

## Decision status

No single model is a resolved general winner across the panel. Treat the ranking as a screening result and inspect per-language effects.

For GPT-5.6 Terra, ten examples resolved above both zero and three on the matched anchors.

Reported API cost: $1.0132; failures: 2 of 120 calls.

This screen can identify large, consistent differences. Small or language-dependent differences require a new confirmation panel.
