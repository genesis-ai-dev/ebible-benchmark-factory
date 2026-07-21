# Research contract: Luna beyond ten examples

## Decision

Choose the smallest of 10, 15, or 20 retrieved gold examples that is supported
for GPT-5.6 Luna on low-resource translation. The production consequence is
prompt cost and latency: use additional context only when downstream translation
quality improves, not merely because more examples are available.

## Frozen design

Reuse the exact 24 held-out verses, eight languages, 600-example approved pool,
corpus editions, prompt format, and completion caps from the completed Luna
panel. Run all three counts again in one randomized, contemporaneous experiment:

- 8 languages from 8 families and 6 macroareas;
- 3 paired verses per language;
- 10, 15, and 20 branching-retrieved gold examples per verse;
- 72 full-run calls plus a separate three-call smoke;
- exact `openai/gpt-5.6-luna`, reasoning disabled, temperature omitted;
- nine concurrent workers.

For each verse, retrieve the top 20 once and use exact prefixes for the smaller
counts. Validation must prove that every top-10 prefix and rendered top-10
prompt is byte-identical to the previous Luna run. Evaluation references remain
excluded from the approved retrieval pool.

## Inference frozen before calls

Sentence chrF++ is primary and languages receive equal weight. Estimate 15−10
and 20−15 with a hierarchical paired bootstrap over languages and then verses.
Apply Holm correction across these two adjacent-count primary comparisons. An
increase is resolved only when its 95% interval is entirely above zero and its
Holm-adjusted p-value is below .05. One chrF point is the practical reference
threshold; an interval crossing zero is unresolved, not equivalence.

Twenty minus ten, prompt tokens, reported cost, failures, format compliance,
and per-language effects are secondary. If both adjacent steps resolve, prefer
20 among the tested counts. If only 15−10 resolves, prefer 15. If neither
resolves, retain 10. Twenty is a tested ceiling, never a proven global optimum.

## Cost gate and pre-full amendment

The original full-run projection was $0.22 with a $0.35 stop-and-review gate.
The three-call smoke cost $0.017538: $0.004463 at 10 examples, $0.005821 at 15,
and $0.007254 at 20. Linear projection for all 24 paired units is therefore
$0.420912. Before the full run, the projection was corrected to $0.421 and the
ceiling amended to $0.50. This is a cost-control amendment only; no sampling,
prompt, model, outcome, or inference choice changed.

The smoke used exact `openai/gpt-5.6-luna` through Azure, reported zero
reasoning tokens, ended normally in all three arms, and needed no format repair.
The three translations were recorded successfully. The generic CLI initially
exited while trying to calculate a paired bootstrap from a one-unit smoke, for
which at least two differences are required; this was not an API or translation
failure. The runner now marks one-pair inference unavailable, and the stored
smoke was finalized without another model call.

## Claim boundary

This is a paired development extension on the same eight languages. It can set
the economical Luna default for this benchmark family, but broad production
policy still requires confirmation on newly selected languages.

## Status

The design was frozen in commit `3734cd3` before any 10/15/20 calls. Offline
audit passed, including 24 exact parent-prompt checks and 1,080 approved-example
checks. The smoke passed its technical gates, and the cost-only amendment above
was recorded before the full run.

## Results (added after execution)

The immutable full run is
`benchmark_results/low-resource-panel-luna-cardinality/20260721T033503Z-8ab373e9`
(run ID `20260721T033503Z-low-resource-panel-luna-cardinality-8ab373e9`, trials
SHA-256 `11455246d05878edd142cee209ada5cc1bf41eb620cb99d68f04142476e4e11d`).
It completed on 2026-07-20/21 with 24 paired verses across the eight frozen
English-to-target language conditions and 72/72 usable calls. All calls routed
to exact `openai/gpt-5.6-luna` on Azure, reported zero reasoning tokens, and
used the frozen throughput provider policy.

Equal-language-weighted mean chrF++ was 34.87 at ten examples, 35.51 at fifteen,
and 38.33 at twenty. The predeclared adjacent effects were:

- 15−10: +0.64 `[-1.95, +3.13]`, Holm-adjusted p=.6123;
- 20−15: +2.82 `[-1.07, +6.62]`, Holm-adjusted p=.3020.

Neither adjacent increase resolved under the frozen primary rule. The
predeclared secondary 20−10 effect was +3.46 `[+0.31, +6.45]`. Thus the data
support a total benefit from twenty over ten, but do not reliably identify
which five-example increment supplies it. Under the conservative frozen rule,
retain ten as the economical default; for a quality-first deployment, twenty
is the promising setting to confirm on newly selected languages.

Twenty examples increased mean prompt tokens from 1,557 to 3,035 per call and
increased the 24-call cell cost from $0.0529 to $0.0763. The full run cost
$0.195804. There were no API failures or unusable translations. Twelve outputs
across five paired units omitted some or all wrapper markup and were parsed
locally; excluding those units left both adjacent contrasts unresolved. One
complete, tagged translation had a provider `content_filter` finish label and
was scored normally.

This is still a development extension on only eight languages with three verses
per language. Its intervals allow meaningful heterogeneity, especially for
20−15. Confirmation should select fresh low-resource languages and preregister
20−10 as a primary contrast if the production choice is directly ten versus
twenty, rather than requiring both adjacent steps to resolve.
