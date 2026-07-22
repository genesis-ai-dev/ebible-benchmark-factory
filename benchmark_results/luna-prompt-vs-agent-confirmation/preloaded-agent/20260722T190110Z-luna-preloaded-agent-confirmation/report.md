# Prompted Luna versus explore-first Luna agent

Every overall mean gives each language equal weight.

| System | Macro chrF++ | Failures |
|---|---:|---:|
| Prompted Luna — full-corpus top ten | 49.91 | 0/36 |
| Luna agent — explore-first project | 49.97 | 0/36 |

Primary agent-minus-prompted effect: +0.06 `[-3.11, +3.22]`; 7/12 language means favored the agent.

| Written-resource tier | Languages | Prompted | Agent | Agent − prompted (95% CI) |
|---|---:|---:|---:|---:|
| Sparse | 8 | 41.13 | 42.41 | +1.28 `[-1.98, +4.34]` |
| Moderate | 2 | 66.22 | 60.97 | -5.25 `[-10.79, +0.29]` |
| Broad | 2 | 68.68 | 69.21 | +0.52 `[-9.47, +10.13]` |

The frozen confirmation rule requires at least +2 chrF++ and a positive 95% lower bound.
Moderate and broad tier intervals are descriptive because each contains only two languages.
