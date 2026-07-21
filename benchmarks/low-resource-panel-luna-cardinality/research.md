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

## Cost gate

The full 72-call run is projected at $0.22 from measured Luna token use and
prompt growth. Stop after smoke if the exact model differs, reasoning tokens are
nonzero, ordinary outputs hit the completion cap, or projected full cost
exceeds $0.35.

## Claim boundary

This is a paired development extension on the same eight languages. It can set
the economical Luna default for this benchmark family, but broad production
policy still requires confirmation on newly selected languages.

## Status

Frozen before any 10/15/20 cardinality calls; awaiting offline audit and smoke.
