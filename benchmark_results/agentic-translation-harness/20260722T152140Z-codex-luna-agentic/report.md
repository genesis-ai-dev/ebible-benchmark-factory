# Agentic translation harness result

Every macro mean gives each language equal weight.

| System | Mean chrF++ | Failures |
|---|---:|---:|
| Codex Luna — searchable project | 35.15 | 3/24 |
| Codex Luna — static ten-example batch | 31.45 | 3/24 |
| Raw Luna — ten examples | 35.75 | 0/24 |
| Raw Fable — ten examples | 38.10 | 2/24 |
| Raw Sonnet — ten examples | 29.55 | 3/24 |

| Contrast | Effect (95% CI) |
|---|---:|
| Project − static | +3.70 `[-12.26, +18.49]` |
| Static − raw Luna | -4.30 `[-12.41, +1.00]` |
| Project − raw Luna | -0.60 `[-14.78, +10.46]` |
| Project − Fable | -2.94 `[-23.46, +12.19]` |
| Project − Sonnet | +5.60 `[-9.49, +17.33]` |

## Valid-session sensitivity (post-hoc)

This excludes a whole language-arm session when Codex returned an invalid or unrelated payload. It does not replace the primary intent-to-treat result.

| Contrast | Languages / verses | Effect (95% CI) |
|---|---:|---:|
| Project − static | 6 / 18 | +5.53 `[-2.58, +14.39]` |
| Static − raw Luna | 7 / 21 | -0.60 `[-2.92, +1.63]` |
| Project − raw Luna | 7 / 21 | +5.65 `[-2.39, +12.76]` |

The primary project-minus-static rule requires at least +2 chrF++ and a positive lower confidence bound.
