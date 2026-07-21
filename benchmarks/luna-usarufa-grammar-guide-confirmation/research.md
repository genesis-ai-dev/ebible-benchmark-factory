# Research contract: paired Usarufa grammar-guide confirmation

## Why this run exists

The earlier ten-call screen added one frozen, corpus-induced conservative
Usarufa grammar guide to stored baseline prompts. It improved mean chrF++ by
1.78 with 8 of 10 verse-level wins, but that comparison reused older baseline
outputs. This run measures the same intervention against fresh baseline calls
made in the same randomized batch.

## Frozen design

For each of the same ten previously selected, evaluation-disjoint Usarufa
verses, the baseline prompt is byte-identical to the corresponding prompt from
the frozen coverage-gated-aids parent result. It contains 20 approved gold
examples selected by branching retrieval. The treatment changes only one
thing: immediately before the unchanged final source verse, it inserts the
same conservative grammar guide used in the screen. The guide was frozen and
hashed before this run, contains no query-specific target lexicon, and will
not be edited after inspecting confirmation outcomes.

Exact `openai/gpt-5.6-luna` is used with reasoning disabled and temperature
omitted. All 20 calls are shuffled by the runner and executed concurrently.
The primary estimand is the paired mean sentence chrF++ change. BLEU, TER,
win count, token/cost overhead, and manual semantic inspection are secondary.

## Decision rule

Advance to an outcome-blind second-language test if the paired mean is at
least +2.0 chrF++, or if the 95% paired bootstrap interval is entirely positive
with at least 7 of 10 verse-level wins and no major new semantic failure.
Otherwise record the replication as failed or ambiguous. No guide revisions
are permitted in response to these ten outcomes.

## Result

The design was frozen in commit `8a2dd0c` before calls. All 20 calls succeeded
for $0.059195. The contemporaneous baseline averaged 27.04 sentence chrF++ and
the grammar-guide arm averaged 27.46: a paired change of **+0.41**, with 95%
bootstrap CI `[-1.87, +3.03]` and only 5 of 10 verse-level wins. The treatment
added 487 prompt tokens on average. TER moved in the favorable direction by
9.33 points, but its interval also crossed zero (`[-24.65, +0.80]`).

This does not satisfy either frozen advance rule: the mean is below +2, the
chrF interval is not entirely positive, and the win count is below 7 of 10.
The earlier screen's +1.78 effect therefore did not replicate. Descriptively
averaging each verse's effect over the screen and confirmation gives +1.10
chrF with a post-hoc verse-clustered interval of `[-0.23, +2.81]`; this is not
a substitute for the preregistered confirmation.

Manual source/reference inspection also cautions against treating individual
chrF gains as semantic repairs. The largest measured gain, Hebrews 11:27
(+9.30), does not preserve the reference's attested form for “Egypt” and is
not evidence of a successful content translation. On Revelation 11:16, the
treatment moves toward some reference surface forms but appears less reliable
on the twenty-four-elders construction. Without a fluent human Usarufa judge,
these are conservative error flags rather than authoritative adequacy scores.

**Decision:** failed/ambiguous replication. Do not advance this frozen guide
to another language and do not tune it on these outcomes. The next clean test
should isolate source-only semantic decomposition, which was confounded with
alignment/concordance evidence in the previous fresh coverage-gated run.
