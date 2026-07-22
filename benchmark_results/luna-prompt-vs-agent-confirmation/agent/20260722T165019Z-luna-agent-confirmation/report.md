# Prompted Luna versus explore-first Luna agent

Every overall mean gives each language equal weight.

| System | Macro chrF++ | Failures |
|---|---:|---:|
| Prompted Luna — full-corpus top ten | 49.91 | 0/36 |
| Luna agent — explore-first project | 48.12 | 0/36 |

Primary agent-minus-prompted effect: -1.78 `[-5.00, +1.54]`; 3/12 language means favored the agent.

| Written-resource tier | Languages | Prompted | Agent | Agent − prompted (95% CI) |
|---|---:|---:|---:|---:|
| Sparse | 8 | 41.13 | 41.58 | +0.45 `[-2.76, +3.93]` |
| Moderate | 2 | 66.22 | 60.34 | -5.89 `[-11.50, -0.67]` |
| Broad | 2 | 68.68 | 62.08 | -6.60 `[-13.89, +1.55]` |

The frozen confirmation rule requires at least +2 chrF++ and a positive 95% lower bound.
Moderate and broad tier intervals are descriptive because each contains only two languages.
