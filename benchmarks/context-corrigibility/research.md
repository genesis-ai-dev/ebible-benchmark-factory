# Research contract: context corrigibility

> Naming clarification: this experiment measures the value of correcting raw
> example targets while holding the example count at 15. It does **not** test
> context cardinality. The all-gold example-count curve is the separate
> [`context-cardinality`](../context-cardinality) benchmark.

## Decision

Should unverified machine drafts be admitted as reusable translation examples,
and how much value appears as those exact examples are human-corrected?

## Preregistered design

For each of 120 fresh held-out English-to-Swahili verses, branching BM25
selects the same 15 source examples from a frozen bank of 200 prior Qwen drafts.
The four paired arms replace 0, 5, 10, or 15 of those target sides with their
gold corrections. Corrected slots are nested and deterministically randomized
per held-out verse, so example sources, order, target verse, model, and prompt
format remain fixed.

The primary estimand is paired mean sentence chrF++ for `corrected_15` minus
`corrected_00`. The practical threshold is 2 chrF++ in either direction.
Intermediate arms describe the response curve and are Holm-adjusted against the
all-raw baseline. BLEU, TER, and capped word edits are secondary outcomes.

## Data isolation

The 200 raw targets come from the canonical legacy Silver Path draft-bank
artifact. They were generated once by `qwen/qwen3.5-9b` from 15 approved gold
examples and are frozen before this experiment. Every corpus index used by that
legacy study—619 starting examples, 200 draft-bank verses, and 120 test
verses—is excluded from this benchmark's evaluation sample. Evaluation
references are never used in retrieval, correction assignment, or prompts.

This is a one-generation context-dose replication. It does not estimate a
recursive project in which new raw outputs are repeatedly added to later
prompts, and gold references simulate perfect correction rather than actual
human edits.

## Execution log

- Date: 2026-07-20
- Full run: `20260720T165824Z-context-corrigibility-c87223b9`
- Smoke run: `20260720T165712Z-context-corrigibility-823977be`
- Model requested and returned: `qwen/qwen3.5-9b`
- Provider policy: OpenRouter throughput routing
- Providers across 480 frozen rows: Venice 211, Together 173,
  SiliconFlow 68, Parasail 28
- Full-run API attempts: 492 for 480 retained rows; four responses exhausted
  retries after reaching the 200-token limit and were scored as empty
- Reported cost attached to retained attempts: $0.0914. Discarded retry-attempt
  cost was not exposed by this runner version, so actual billing is slightly
  higher.
- Format behavior: 26 responses followed the XML contract, 450 usable plain
  translations were recovered without retry, and four truncations failed.

## Result and product decision

The primary all-gold versus all-raw comparison is **unresolved**. Mean sentence
chrF++ was 42.22 with zero corrected examples and 42.95 with all 15 corrected.
The paired effect was +0.74 chrF++, 95% bootstrap CI `[-0.90, 2.31]`, with a
Holm-adjusted p-value of 0.358. The interval includes no effect and a benefit
above the preregistered 2-point practical threshold. Reversing the contrast,
it also does not rule out raw context costing slightly more than 2 points.
Therefore this run does not establish either a practically important correction
benefit or equivalence between raw and gold context.

| Corrected targets out of 15 | Mean chrF++ | Effect versus all raw (95% CI) |
|---:|---:|---:|
| 0 | 42.22 | reference |
| 5 | 43.10 | +0.88 `[-0.02, 1.82]` |
| 10 | 43.30 | +1.08 `[-0.10, 2.31]` |
| 15 | 42.95 | +0.74 `[-0.90, 2.31]` |

The intermediate doses point in a favorable direction but do not establish a
monotonic response. The post-hoc linear slope was +0.24 chrF++ per five
corrections, CI `[-0.29, 0.75]`. Secondary outcomes offer limited evidence that
some correction reduces editing burden: five corrections changed TER by -2.48
`[-4.90, -0.44]` and capped edits by -0.31 `[-0.60, -0.02]`; ten corrections
changed capped edits by -0.41 `[-0.76, -0.06]`. These secondary contrasts were
not the primary decision rule.

Operational sensitivities did not reverse the main conclusion. The all-gold
effect was +0.88 `[-0.44, 2.20]` on 117 complete pairs and +1.15
`[-0.27, 2.63]` after provider adjustment. A complete same-provider subset was
more favorable at +2.66 `[0.38, 4.88]`, n=41, but provider matching is a
post-hoc selected subset and cannot replace the randomized all-row estimate.

Gold contexts averaged 1,434 prompt tokens versus 1,473 for raw contexts, a
2.7% reduction caused by the corrected targets being shorter. That is part of
the realistic treatment bundle but prevents attributing the point estimate to
linguistic accuracy alone.

### Decision

Do not treat unverified drafts as empirically equivalent to corrected examples,
but do not claim this fixed 15-example experiment proves that correction
materially improves the next translation. Keep raw and approved context stores
separate because this run remains compatible with modest harm from raw context
and because the earlier longitudinal project simulation found a cumulative
gold advantage. The near-identical point estimate to the legacy forced-dose
comparison is a useful replication of its uncertainty, not a confirmation of
the separate natural-retrieval or multi-generation effects.

The next decisive test remains an interleaved longitudinal benchmark with
several independently generated project histories and fixed held-out probes.
