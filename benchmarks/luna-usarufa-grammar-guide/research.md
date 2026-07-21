# Research contract: corpus-induced grammar guide

## Mission

Test whether a reusable target-language structure, rather than additional
verse examples or per-query lexical hints, improves Luna's Usarufa output.

## Artifact design

Before translation calls, Claude Sonnet 4.6 with reasoning disabled examines a
deterministic 80-pair subset of the frozen 600 approved translations. It emits
one sub-900-word descriptive guide covering repeated structural evidence:
constituent order, role/case marking, pronouns and number, verb morphology,
negation, questions, quotations, coordination, and discourse. It is explicitly
forbidden from producing a content-word dictionary or any evaluation-specific
translation. The first raw guide failed preflight by conflating second-person
forms and mislabeling an inability construction as an imperative. It is kept
for provenance but rejected. A short conservative guide removes those claims,
weakens uncertain morphology to observations, and tells Luna to defer to role-
matched approved examples. Both artifacts are frozen and hashed.

## Planned comparison

On the same ten fresh coverage-gap verses, add the reusable grammar guide to
the exact stored baseline prompts. No semantic scaffold or lexical concordance
is supplied. Exact Luna is used with reasoning disabled and temperature
omitted. The OpenRouter weekly key limit prevented another contemporaneous
baseline, so this ten-call extension is compared directionally with the exact
stored parent outcomes and requires a paired rerun if positive.

Success requires at least +2 mean chrF against the stored baseline without new major semantic
failures, or at least four clear role/morphology repairs with no more than one
major new failure. This remains single-language exploratory confirmation.

The accepted raw guide call cost $0.054858. Earlier format-contract attempts
may also have incurred provider charges and are treated as development
overhead. A replacement phenomenon-stratified guide call was rejected before
billing when the weekly key limit could not reserve its requested completion.

## Result

All ten Luna guide calls succeeded for $0.022972. Relative to the exact stored
parent baseline, mean sentence chrF increased from 27.96 to 29.74: +1.78 with a
conditional paired bootstrap interval of `[+0.23, +3.36]`. Eight of ten verses
improved. The largest changes were Hebrews 11:27 (+6.14), 2 Thessalonians 3:17
(+5.40), and Mark 14:61 (+3.36); James 1:27 was effectively flat (−0.14), and
Revelation 11:16 fell by 3.00. The guide added 487 prompt tokens on average.

This is the first promising non-example-only direction in this research line,
not a confirmed success. It narrowly misses the preregistered +2 practical
threshold, and the conditional interval ignores cross-run model nondeterminism
because the weekly key cap prevented a fresh baseline. The exact next action is
a contemporaneous two-arm rerun of baseline versus this frozen conservative
guide, preferably followed by a new-language test if it replicates.
