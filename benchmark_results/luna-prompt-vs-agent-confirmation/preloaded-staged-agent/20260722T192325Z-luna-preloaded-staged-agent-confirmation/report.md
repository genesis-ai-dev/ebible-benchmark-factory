# Prompted GPT-5.6 Luna versus preloaded staged GPT-5.6 Luna agent

Every overall mean gives each language equal weight.

| System | Macro chrF++ | Failures |
|---|---:|---:|
| Prompted GPT-5.6 Luna — full-corpus top ten | 49.91 | 0/36 |
| GPT-5.6 Luna agent — preloaded top ten plus staged research | 51.70 | 0/36 |

Primary agent-minus-prompted effect: +1.80 `[-1.72, +5.74]`; 8/12 language means favored the agent.

| Written-resource tier | Languages | Prompted | Agent | Agent − prompted (95% CI) |
|---|---:|---:|---:|---:|
| Sparse | 8 | 41.13 | 44.12 | +2.98 `[-0.52, +6.84]` |
| Moderate | 2 | 66.22 | 62.78 | -3.45 `[-5.29, -0.96]` |
| Broad | 2 | 68.68 | 70.98 | +2.30 `[-10.83, +19.49]` |

The frozen confirmation rule requires at least +2 chrF++ and a positive 95% lower bound.
Moderate and broad tier intervals are descriptive because each contains only two languages.
