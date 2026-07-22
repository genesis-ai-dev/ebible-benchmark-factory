# Result: prompted Luna versus explore-first Luna agent

The fresh confirmation did **not** reproduce the earlier apparent agent gain.
Across twelve languages and three new shared verses, prompted Luna scored 49.91
chrF++ and the explore-first Luna agent scored 48.12. The paired agent effect
was -1.78 chrF++ `[-5.00, +1.54]`, and prompted Luna won nine of twelve language
means.

For the eight sparse written-resource languages—the intended production use
case—the systems were essentially tied: agent minus prompted was +0.45
`[-2.76, +3.93]`. The agent workflow therefore does not have a demonstrated
general quality advantage over a strong full-corpus few-shot prompt.

## Frozen design

- Exact model: GPT-5.6 Luna, reasoning disabled in both systems.
- Panel: 36 fresh translations, using three shared held-out verses in twelve
  languages from twelve families.
- Resource allocation: eight sparse, two moderate, and two broad written-
  resource languages. The labels are a corpus-resource proxy, not a claim about
  model training exposure.
- Prompted arm: one raw OpenRouter call per verse with the deterministic top ten
  from the masked full-corpus BranchingBM25 retriever.
- Agent arm: one isolated three-verse Codex session per language with the same
  masked full corpus and retriever, plus shell/code tools and the mandatory
  passage, parallel, concordance, cross-task, and semantic-check protocol.
- New verses: Acts 5:29, Acts 2:5, and Matthew 27:3. Selection was deterministic,
  length-stratified, and excluded every recorded historical evaluation row.
- Primary rule: at least +2 chrF++ with a positive language-clustered 95% lower
  bound.

The design and input hashes were committed before any calls. The preflight
reproduced all selections, constructed 36 leak-free prompts, and confirmed ten
visible examples per trial.

## Result

| System | Equal-language chrF++ | Failed outputs |
|---|---:|---:|
| Prompted Luna, full-corpus top ten | 49.91 | 0/36 |
| Explore-first Luna agent | 48.12 | 0/36 |

Agent minus prompted was -1.78 `[-5.00, +1.54]`. The frozen confirmation rule
did not pass. The observed language-level minimum detectable effect was about
3.60 chrF++, so this study rules out neither a small benefit nor a small harm;
it does rule against treating the earlier +3.64 estimate as an established
general gain.

![Fresh prompted-versus-agent confirmation](../../docs/luna-prompt-vs-agent-confirmation.svg)

## Resource tiers

| Written-resource tier | Languages | Prompted | Agent | Agent − prompted |
|---|---:|---:|---:|---:|
| Sparse | 8 | 41.13 | 41.58 | +0.45 `[-2.76, +3.93]` |
| Moderate | 2 | 66.22 | 60.34 | -5.89 `[-11.50, -0.67]` |
| Broad | 2 | 68.68 | 62.08 | -6.60 `[-13.89, +1.55]` |

The sparse estimate is the only reasonably replicated tier result and is a
null. The moderate and broad estimates each contain only two languages and are
descriptive. They suggest that extra exploration may be especially unnecessary
when Luna already knows conventional target-language biblical phrasing, but the
study was not powered to establish a resource-tier interaction.

## Behavior and reliability

The treatment manipulation clearly worked:

- all twelve agent sessions translated successfully after applying the frozen
  structural retry policy;
- two full-run sessions were retried once after returning line-number-zero
  schema failures, and their second attempts completed;
- all 36 required BM25 task searches were covered;
- all twelve sessions wrote valid exploration evidence;
- the agent averaged 7.2 completed tools, 87.2 seconds, and 189,113 reported
  input tokens per three-verse project; and
- there were no input mutations, reference leaks, network attempts, or other
  command-policy violations.

Raw Luna's 36 calls cost $0.0691 and averaged 1,377 prompt tokens each. Codex
did not report dollar cost, but the operational difference is large. This was
not a case where the agent silently failed to use tools: it explored more and
still did not improve the average outcome.

## Qualitative inspection

The language pattern is heterogeneous rather than uniformly harmful:

- Vwanji improved on all three verses and gained +8.33 chrF++ on average. Its
  Acts 2:5 agent output was substantially closer to the corpus reference than
  the prompted output.
- Tzotzil gained +1.95 on average, driven by a +14.29 improvement on Acts 2:5.
  Limbu gained +0.93.
- The other five sparse languages lost between 0.33 and 2.46 points on average.
  This leaves no stable sparse-language advantage.
- French prompted Luna exactly reproduced the held-out reference on two verses;
  the agent returned semantically reasonable paraphrases but lost reference
  agreement. Japanese showed a similar, smaller conventional-phrasing effect.

The higher-resource losses therefore should not automatically be read as large
human-judged adequacy losses. Conversely, the sparse-language chrF++ gains need
bilingual validation too. The automatic result answers the screening question:
forced agent exploration is not reliably more reference-aligned than the
strong raw prompt.

## Decision

Use **prompted Luna with full-corpus retrieval as the default**. It is simpler,
far cheaper operationally, and at least as good on this fresh panel. The earlier
exploratory +3.64 estimate should be treated as a non-replicated result.

An agent may still be useful as a targeted fallback for particular languages or
cases—Vwanji is the strongest lead—but the current data do not supply a reliable
language-agnostic trigger. Any fallback policy should be tested prospectively
and evaluated with blinded bilingual judgments rather than selected from these
same outputs.

The raw calls, agent traces, automatic retry records, project manifests,
integrity audit, and language-clustered analysis are preserved under
[`benchmark_results/luna-prompt-vs-agent-confirmation`](../../benchmark_results/luna-prompt-vs-agent-confirmation).
