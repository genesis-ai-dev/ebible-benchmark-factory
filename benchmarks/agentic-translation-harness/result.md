# Result: project-level agentic translation

The searchable Codex project initially appeared to produce a strong translation
gain, but a raw-model replay recovered almost all of it using only the project's
newly retrieved ten examples. This benchmark therefore does **not** demonstrate
a translation-quality gain from the agent harness beyond improved few-shot
retrieval.

## Frozen design

- Model: exact GPT-5.6 Luna through Codex CLI 0.144.0-alpha.4, reasoning off.
- Panel: 24 held-out verses, three each in eight languages from eight families.
- Static arm: one three-verse session per language with the exact ten examples
  from each stored raw Luna prompt. Those examples had been retrieved from a
  frozen 600-verse approved pool.
- Project arm: one three-verse session per language with the full English
  source, verse references, masked target project, branching-BM25 search over
  all valid corpus rows, and ordinary local shell/code tools.
- Controls: ephemeral sessions, project-only filesystem access, no web/network,
  apps, plugins, memories, or multi-agent delegation. A pre-run scan found no
  held-out reference text; input hashes did not change during any session.

## Primary intent-to-treat result

One static Tzotzil session and one project Vwanji session returned unrelated
translations with invalid line/reference identifiers. They were preserved as
whole-session failures and their three outputs scored zero, as preregistered.

| System | Macro chrF++ | Failed translations |
|---|---:|---:|
| Codex project | 35.15 | 3/24 |
| Codex static | 31.45 | 3/24 |
| Raw Luna, ten examples | 35.75 | 0/24 |
| Raw Fable, ten examples | 38.10 | 2/24 |
| Raw Sonnet, ten examples | 29.55 | 3/24 |

Project minus static was +3.70 chrF++ `[-12.26, +18.49]`. The point estimate
cleared the +2 practical threshold, but the lower interval did not, so the
preregistered rule did not pass. The two unrelated failures landed in opposite
arms and dominated this small panel.

Excluding failed sessions as a labeled post-hoc sensitivity, project minus
static was +5.53 `[-2.58, +14.39]` over 18 paired verses in six languages.
Project minus raw Luna was +5.65 `[-2.39, +12.76]` over 21 verses in seven
languages. The project arm beat raw Luna in every normally completed language;
the static arm was essentially tied with raw Luna at -0.60
`[-2.92, +1.63]`.

## One-time failure diagnostic

Both anomalous sessions were rerun exactly once with the frozen projects and
settings. Both completed normally, passed the integrity audit, and the project
Vwanji agent invoked branching search for all three tasks. Replacing only those
two failed sessions yields this diagnostic—not a replacement primary result:

| System | Macro chrF++ | Difference from raw Luna |
|---|---:|---:|
| Codex project | 43.75 | +8.00 `[-0.12, +15.79]` |
| Codex static | 35.65 | -0.10 `[-2.45, +2.13]` |
| Raw Luna | 35.75 | — |

The bundled project-minus-static contrast was +8.09 chrF++
`[+0.19, +16.89]`, with all eight language means favoring project search.
Gata' was effectively tied (+0.04); the other gains ranged from +1.89 to
+27.31. Project versus Fable was +5.65 `[-2.79, +14.03]`, so this screen does
not establish superiority over Fable. More importantly, this comparison changed
both the harness and the retrieval candidate pool, so it cannot identify a
uniquely agentic effect.

## Raw retrieval replay

To remove that confounder, raw Luna was called once on every held-out verse with
the exact deterministic top ten returned by the project arm's full-corpus
BranchingBM25 search. It received no project files, persistent session, shell,
or other tools. The 24 calls had no failures and cost $0.0604.

| System | Macro chrF++ | Difference from stored raw Luna |
|---|---:|---:|
| Codex project | 43.75 | +8.00 `[-0.12, +15.79]` |
| Raw Luna, full-corpus retrieval replay | 42.81 | +7.06 `[+1.05, +14.65]` |
| Codex static | 35.65 | -0.10 `[-2.44, +2.12]` |
| Raw Luna, stored retrieval | 35.75 | — |

Project minus retrieval replay was only +0.94 chrF++
`[-6.84, +6.49]`. The project agent won six language means, but lost Gata' and
Limbu; the interval is compatible with meaningful gain, no effect, or harm.
The replay improved on the stored raw prompt in seven of eight languages.

The two example sets overlapped by only 0.46 of ten examples per verse on
average. The reason is structural: the earlier low-resource benchmark selected
examples only from its frozen 600-row approved pool, whereas the project search
could use the full masked translation corpus. For the largest Vwanji gain, it
found the nearly identical parallel in Mark 10:31. Raw Luna can exploit that
evidence too; agentic reasoning is not required for the observed improvement.

![Agentic translation benchmark result](../../docs/agentic-translation-harness.svg)

## Decision

The production-relevant win is **full-corpus retrieval**, not a demonstrated
agent-harness advantage. Codex batching with the stored examples reproduced raw
Luna, and raw Luna with the project retriever reproduced the project agent.
Until a matched-evidence comparison resolves above zero, the cheaper and simpler
design is to run the stronger retrieval pipeline and send its selected examples
directly to the translation model.

If the agentic direction continues, the next benchmark must hold the exact
retrieved evidence fixed between raw and agent arms, then expose only additional
project navigation, code, iteration, or persistent cross-verse memory to the
agent. It should freeze retry rules in advance and add bilingual accept/revise
judgments for the largest differences. Agent cost should also be measured on a
metered API: the Codex run reported token usage but no dollar cost.

Raw sessions, JSONL traces, file manifests, failure payloads, audits, and both
analyses are preserved in
[`benchmark_results/agentic-translation-harness`](../../benchmark_results/agentic-translation-harness).
