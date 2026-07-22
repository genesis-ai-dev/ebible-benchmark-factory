# Result: preloaded, staged Luna agent

The corrected agent design moved the result in the expected direction, but did
not establish a general gain on this small panel. Prompted Luna with the
full-corpus top ten scored 49.91 chrF++; the same Luna model given those exact
top-ten pairs at launch, forced through a gated research turn, and then resumed
for translation scored 51.70. The equal-language paired effect was +1.80
`[-1.72, +5.74]`, with eight of twelve language means favoring the agent.

The sparse-resource slice is the strongest lead: seven of eight languages
improved, for +2.98 chrF++ `[-0.52, +6.84]`. That interval still crosses zero,
so this is promising evidence rather than a statistically secure result.

![Preloaded staged Luna agent follow-up](../../docs/luna-preloaded-staged-agent.svg)

## What changed

This follow-up corrects a real weakness in the original confirmation. The
original agent had to call the retriever before seeing the comparator's ten
examples. Here, every language session received all 30 exact ordered example
pairs for its three tasks directly in the launch prompt.

The benchmark also discovered that prompt wording alone was insufficient to
guarantee agent behavior. A first full run achieved only 9/12 exploration
compliance; two stronger one-turn prompt variants then failed their Assyrian
smoke gates. Those runs are retained as diagnostics and were not substituted
into the final result.

The accepted harness used a mechanically staged same-session workflow:

1. Launch Luna with all baseline examples, the source tasks, the full masked
   corpus, and research instructions, without the final translation schema.
2. Require tool-based exploration and `.runner/evidence.json`.
3. Only after the evidence gate passes, resume that exact Codex session with
   the translation schema and request all three translations.

This makes the treatment precisely “strong few-shot prompt plus additional
agentic research,” rather than hoping a one-turn agent chooses to explore.

## Quality result

| System | Equal-language chrF++ | Language wins | Failures |
|---|---:|---:|---:|
| Prompted Luna, full-corpus top ten | 49.91 | 4/12 | 0/36 |
| Preloaded staged Luna agent | 51.70 | 8/12 | 0/36 |

| Written-resource tier | Languages | Prompted | Staged agent | Difference |
|---|---:|---:|---:|---:|
| Sparse | 8 | 41.13 | 44.12 | +2.98 `[-0.52, +6.84]` |
| Moderate* | 2 | 66.22 | 62.78 | -3.45 `[-5.29, -0.96]` |
| Broad* | 2 | 68.68 | 70.98 | +2.30 `[-10.83, +19.49]` |

`*` The moderate and broad strata contain only two languages and are
descriptive. French lost 1.35 points while Japanese gained 5.95, so the broad
mean should not be generalized.

The sparse-language pattern was heterogeneous but mostly positive: Assyrian
gained +7.83, Usarufa +6.82, Limbu +4.74, Vwanji +3.04, Tzotzil +1.92, Kaiwá
+1.53, and Martu Wangka +0.85. Gata' lost 2.87.

## Integrity and cost

The final run passed every gate:

- 12/12 sessions created valid exploration evidence;
- all 36 required retrieval lines were covered, with 39 search invocations;
- all 36 translations parsed, with no retries or failures;
- no held-out reference leaks, input mutations, network attempts, or policy
  violations occurred.

The staged agent averaged 8.25 completed tool calls, 72.6 seconds, and 370,240
reported input tokens per three-verse language project. The raw comparator
averaged 1,377 prompt tokens per verse and all 36 calls cost $0.0691. The agent
therefore buys a suggestive quality increase with an enormous context and
latency increase.

## Decision

The corrected result supports a larger, sparse-focused replication: the
overall point estimate improved by +1.80 and seven of eight sparse languages
improved. It does **not** yet justify replacing the simple prompted pipeline in
production because the confidence intervals remain wide and the agent workflow
is much more expensive.

A next confirmatory run should focus on more sparse languages, retain the exact
same staged harness, and ideally include blinded bilingual judgments. Do not
tune the workflow further on these same 36 references.

The full sessions, phase traces, initial prompts, evidence records, integrity
audit, and paired analysis are under
[`benchmark_results/luna-prompt-vs-agent-confirmation/preloaded-staged-agent`](../../benchmark_results/luna-prompt-vs-agent-confirmation/preloaded-staged-agent).
