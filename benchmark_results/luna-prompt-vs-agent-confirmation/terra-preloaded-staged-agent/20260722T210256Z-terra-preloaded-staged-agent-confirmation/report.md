# Prompted GPT-5.6 Terra versus preloaded staged GPT-5.6 Terra agent

Every overall mean gives each language equal weight.

| System | Macro chrF++ | Failures |
|---|---:|---:|
| Prompted GPT-5.6 Terra — full-corpus top ten | 51.54 | 0/36 |
| GPT-5.6 Terra agent — preloaded top ten plus staged research | 51.70 | 0/36 |

Primary agent-minus-prompted effect: +0.16 `[-3.32, +3.72]`; 5/12 language means favored the agent.

| Written-resource tier | Languages | Prompted | Agent | Agent − prompted (95% CI) |
|---|---:|---:|---:|---:|
| Sparse | 8 | 42.38 | 44.42 | +2.04 `[-2.31, +6.34]` |
| Moderate | 2 | 64.33 | 59.58 | -4.75 `[-11.43, +0.79]` |
| Broad | 2 | 75.40 | 72.91 | -2.49 `[-9.86, +0.18]` |

The frozen confirmation rule requires at least +2 chrF++ and a positive 95% lower bound.
Moderate and broad tier intervals are descriptive because each contains only two languages.
