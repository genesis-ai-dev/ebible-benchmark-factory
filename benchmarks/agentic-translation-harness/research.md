# Research contract: project-level agentic translation

This benchmark tests the user's proposed production shape directly: one agent
receives a whole target-language translation project, not one request per
verse. It must translate three frozen held-out verses in a single session. The
same eight languages and 24 ten-example evaluation units already scored for
Fable, Sonnet, Qwen, Opus, Kimi, Terra, and Luna are reused without selecting on
their outcomes.

The closest causal contrast keeps the Codex CLI, GPT-5.6 Luna, reasoning level,
three-verse batch, instructions, output schema, and local shell/code capability
fixed. `codex_static` exposes only the exact ten example pairs already present
in each raw Luna prompt. `codex_project` instead exposes the full aligned
language project with the three target lines redacted and the factory's exact
branching-BM25 implementation. The agent decides what to read, search, compute,
and reuse across all three translations.

The primary estimand is project minus static equal-language mean sentence
chrF++, with a hierarchical paired bootstrap over languages and verses. A
practical win requires at least +2 chrF++ and a positive 95% lower bound. Stored
raw Luna is a key secondary anchor. Static versus raw measures the broader
Codex system/batching effect; project versus raw measures the complete agentic
system. Neither should be mislabeled as pure tool value. Fable and Sonnet are
additional historical anchors, not matched harness controls.

Every project is generated from frozen corpus hashes. Evaluation references are
scanned out of all agent-visible files before execution. Codex runs ephemerally
with user configuration ignored, project-only filesystem permissions, no
approvals, no web search or subprocess network, no apps/plugins/memories, and no
multi-agent delegation. JSONL traces, usage, local tool calls, elapsed time,
input hashes, and all failures are preserved. The full run may begin only after
one language passes the preregistered two-arm smoke without changing the design.

This is still an automatic-metric screen. A gain in chrF++, BLEU, or TER is a
gain in reference agreement, not proof that bilingual reviewers prefer the
translations. Large wins and losses require manual surface inspection and, if
the direction is promising, a fresh-language confirmation with bilingual human
accept/revise judgments.
