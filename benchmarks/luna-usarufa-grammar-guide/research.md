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
