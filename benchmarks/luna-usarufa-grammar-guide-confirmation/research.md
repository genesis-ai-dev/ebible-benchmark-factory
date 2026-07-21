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

Pending. This document and the executable design are committed before any
confirmation call is made.
