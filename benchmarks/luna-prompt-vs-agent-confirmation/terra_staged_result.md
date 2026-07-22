# Result: staged-agent extension to GPT-5.6 Terra

GPT-5.6 Terra did not benefit measurably from the staged agent harness on this
panel. Prompted Terra with the full-corpus top ten scored 51.54 chrF++; the same
model given those exact examples at launch, required to research the masked
corpus, and resumed for translation scored 51.70. The equal-language paired
effect was +0.16 `[-3.32, +3.72]`, with five of twelve language means favoring
the agent.

The direct model-by-harness interaction also does not support the hypothesis
that Terra benefits more from agency than Luna. Luna's staged-agent effect was
+1.80 `[-1.72, +5.74]`; Terra's was +0.16 `[-3.32, +3.72]`. Terra minus Luna
in agent gain was -1.64 `[-6.46, +2.66]`.

![Luna and Terra staged-agent comparison](../../docs/terra-luna-agent-interaction.svg)

## Quality result

| System | Equal-language chrF++ | Language wins | Failures |
|---|---:|---:|---:|
| Prompted Terra, full-corpus top ten | 51.54 | 7/12 | 0/36 |
| Preloaded staged Terra agent | 51.70 | 5/12 | 0/36 |

| Written-resource tier | Languages | Prompted | Staged agent | Difference |
|---|---:|---:|---:|---:|
| Sparse | 8 | 42.38 | 44.42 | +2.04 `[-2.31, +6.34]` |
| Moderate* | 2 | 64.33 | 59.58 | -4.75 `[-11.43, +0.79]` |
| Broad* | 2 | 75.40 | 72.91 | -2.49 `[-9.86, +0.18]` |

`*` The moderate and broad strata contain only two languages and are
descriptive.

The sparse result remained heterogeneous: Kaiwá (+6.94), Limbu (+7.69), Martu
Wangka (+3.80), Usarufa (+7.56), and Vwanji (+3.44) improved, while Assyrian
(-5.37), Gata' (-1.09), and Tzotzil (-6.64) declined. The interval crosses
zero, and the five-of-eight pattern is weaker than Luna's seven-of-eight
sparse-language result.

## What the model comparison says

Terra started 1.63 points above Luna in the raw prompted condition (51.54
versus 49.91), but the staged agents finished virtually tied (51.697 versus
51.703). That numerical convergence is descriptive, not evidence of a common
quality ceiling. The paired interaction is the appropriate test, and its wide
interval rules out a claim that either model reliably receives the larger
agent boost.

This extension was prospectively registered before any Terra call, and it held
the 36 sources, ordered examples, tools, prompts, research gate, reasoning
setting, metric, and bootstrap fixed. It does reuse the panel developed for the
Luna study, so it is a same-panel model extension rather than an independent
replication.

## Integrity and cost

The full run passed every audit:

- 12/12 sessions created valid exploration evidence;
- all 36 required lines were researched, across 46 search invocations;
- all 72 translations parsed, with no retries or failures;
- no target leakage, input mutation, or command-policy violation occurred.

The Terra agent averaged 8.92 completed tool calls, 91.5 seconds, 410,170
reported input tokens, and 2,898 output tokens per three-verse project. Across
the 12 sessions it reported 4.92M input tokens, 3.53M of them cached, and 34,779
output tokens. Under the user's Codex-app assumption, those agent sessions had
no incremental model charge.

The 36-call OpenRouter comparator cost $0.17072. Two successful Assyrian raw
smoke invocations were retained; including both, total paid API spend for the
extension was $0.21418.

## Decision

There is no evidence here that moving from Luna to Terra makes agentic corpus
research more valuable. The best point estimate for Terra's overall agent gain
is essentially zero, and its raw prompted path is much cheaper and simpler.
The only still-promising lead is a sparse-language-specific agent effect, but
that requires a new, larger panel and ideally blinded bilingual judgment before
production use.

The complete raw calls, sessions, phase traces, evidence, audit, paired
analysis, and interaction analysis are under
[`benchmark_results/luna-prompt-vs-agent-confirmation`](../../benchmark_results/luna-prompt-vs-agent-confirmation).
