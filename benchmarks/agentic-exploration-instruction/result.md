# Result: explore before translating

> **Fresh-confirmation update:** the subsequent twelve-language study did not
> reproduce this apparent gain. Agent minus prompted Luna was -1.78 chrF++
> `[-5.00, +1.54]`; the eight sparse-language effect was +0.45
> `[-2.76, +3.93]`. See the
> [`confirmation result`](../luna-prompt-vs-agent-confirmation/result.md). The
> original result below remains preserved as exploratory history.

The stricter instruction clearly changed Luna's behavior and produced the first
promising evidence in this research line of an agentic gain beyond simply
handing the raw model the best ten retrieved examples. It is not yet a
confirmed win: the preregistered run had two opposite-arm infrastructure
failures, and the clean full-panel estimate comes from their labeled post-hoc
retry.

## What changed

Both arms used exact GPT-5.6 Luna through Codex CLI 0.144.0-alpha.4 with
reasoning off. Each session translated three verses in one language and could
read the same full English corpus, masked target corpus, verse references, and
BranchingBM25 tool. Web, network, memories, plugins, and delegation were
disabled.

The standard instruction required a search for every task and left all other
investigation optional. The treatment required the agent to:

1. search for examples for every target verse;
2. inspect immediate source and available target passage context;
3. identify likely biblical parallels from its knowledge and inspect them;
4. use the target corpus as a concordance for important propositions and roles;
5. reconcile evidence across the three project tasks;
6. check subject, object, polarity, tense/aspect, discourse relation, and omitted
   content before translating; and
7. save a compact evidence record before returning its final translations.

The model was not merely told to “think harder.” The protocol made its evidence
gathering observable and auditable.

## Preregistered result

One deliberate Limbu session and one standard Vwanji session returned three
line-number-zero error rows without inspecting the project. They were preserved
as whole-session failures and scored zero under the frozen intent-to-treat
rule.

| System | Equal-language chrF++ | Failed translations | Mean completed tools |
|---|---:|---:|---:|
| Standard project instruction | 31.33 | 3/24 | 3.0 |
| Deliberate exploration | 38.59 | 3/24 | 5.8 |
| Raw Luna, full-corpus top ten | 42.81 | 0/24 | — |

The primary deliberate-minus-standard effect was +7.26 chrF++
`[-19.01, +31.05]`. It did not pass the frozen requirement of +2 with a
positive lower bound because the two failures landed in opposite languages and
dominated this small panel.

Excluding both affected language pairs gives a labeled successful-session
sensitivity of +10.03 `[+1.31, +20.24]` across six languages and 18 verses,
with six-language bootstrap *p*=0.022. This is encouraging but survivor-biased;
it does not replace the primary result.

## One-time failure diagnostic

The two failed sessions were each rerun once with the frozen project,
instructions, model, and settings. Both completed normally and passed the
integrity audit. Replacing only those failed sessions yields this post-hoc
diagnostic:

| System | Equal-language chrF++ | Difference from raw replay |
|---|---:|---:|
| Deliberate exploration | 46.45 | +3.64 `[-0.11, +7.47]` |
| Raw Luna, full-corpus top ten | 42.81 | — |
| Standard project instruction | 39.55 | -3.26 `[-10.26, +2.88]` |

Deliberate exploration minus standard was +6.90
`[-0.69, +15.81]`, with six of eight language means favoring treatment. The
lower interval bounds narrowly cross zero both against standard and against raw
retrieval replay. The evidence is therefore **promising, not confirmed**.

![Explore-before-translating benchmark result](../../docs/agentic-exploration-instruction.svg)

A simplified team-facing comparison is available as
[`PNG`](../../docs/luna-prompted-vs-agent.png) and
[`SVG`](../../docs/luna-prompted-vs-agent.svg).

## Did Luna actually use more tools?

Yes. On the repaired panel, deliberate sessions averaged 6.6 completed tool
calls versus 3.4 for standard sessions. They averaged 52.8 versus 26.1 seconds
and 183,379 versus 65,344 reported input tokens. Seven of eight treatment
sessions wrote a valid structured evidence record; the eighth performed the
required searches but serialized malformed JSON. There were no source-project
mutations or command-policy violations.

This validates the behavioral manipulation: the instruction caused additional
passage, parallel, and concordance inspection. It does not prove which
individual step caused any quality change. The Codex executions were not
metered in dollars, so the quality-per-dollar tradeoff remains unknown.

## Qualitative inspection

Automatic gains were concentrated but often plausible on inspection:

- Tzotzil improved by +28.86 chrF++ over standard and +8.57 over raw replay.
  On John 6:62, deliberate exploration scored 64.22 versus 13.64 for standard;
  its wording and orthography were much closer to the held-out corpus style.
- Kaiwá improved by +14.25 over standard. On Acts 6:10, deliberate exploration
  scored 48.64 versus 17.20, avoiding the standard output's visibly mismatched
  register.
- Assyrian improved by +8.26 over standard, including sizable gains on Mark
  8:33 and John 18:28 from closer attested terminology.
- Limbu lost 5.44 points in the repaired comparison, so more exploration was
  not uniformly beneficial.

Martu Wangka exposes a different limitation. On Mark 2:24 the reference is an
expanded contextual paraphrase of the Pharisees' question. The standard output
appears to reproduce Jesus's surrounding response and scores 34.51, while the
deliberate output more directly translates the requested question but scores
20.14. Without bilingual review, chrF++ may reward reference imitation over
source adequacy in cases like this.

## Decision

The user's proposed instruction is substantially better than the original
open-ended one as an agent-behavior policy. The present benchmark supports
continuing the direction, but not yet shipping it as a settled quality
improvement. The next run should use fresh languages and verses, freeze an
automatic one-retry policy before execution, retain raw full-corpus retrieval
as the comparator, and add blinded bilingual accept/revise review for the
largest disagreements.

The immutable smoke, primary sessions, traces, audits, analysis, and exact
failure retry are preserved under
[`benchmark_results/agentic-exploration-instruction`](../../benchmark_results/agentic-exploration-instruction).
