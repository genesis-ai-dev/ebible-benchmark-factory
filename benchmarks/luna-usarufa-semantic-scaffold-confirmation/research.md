# Research contract: source-only semantic-scaffold isolation

## Why this is the next test

The five-verse development screen found +0.69 chrF++ for a source-only semantic
scaffold, while target-side contextual concordance hurt. The later fresh test
combined the scaffold, coverage-gap notice, and alignment/concordance evidence
in one treatment and scored −1.49, so it never identified which component was
responsible. This run isolates the source-only component without changing it.

## Frozen design

The ten scaffolds were generated from the final English source alone and
passed source-fidelity preflight before the earlier combined-aid calls. They
contain no Usarufa, gold target reference, inferred target lexicon, or
evaluation outcome. Each simply restates roles, relations, scope, and idioms
more explicitly in English.

For each of the same ten evaluation-disjoint Usarufa verses, the baseline is
the exact 20-gold-example prompt from the latest paired run. The treatment
changes only one thing: it inserts that verse's already-frozen English
scaffold immediately before the unchanged final source verse. Exact Luna is
used with reasoning disabled and temperature omitted. All 20 calls are
randomized by the runner.

This reuse is appropriate for mechanism isolation because the scaffold was
fixed without seeing either the earlier combined treatment's result or this
result. It is not a fresh generalization set. A positive result must be tested
on a new language and new verses.

## Decision rule

Advance to a fresh outcome-blind language if the paired mean is at least +2.0
chrF++, or if the 95% paired bootstrap interval is entirely positive with at
least 7 of 10 wins and no major new semantic failure. Otherwise report the
isolation test as failed or ambiguous. No scaffold may be edited in response
to these outcomes.

## Result

Pending. The design and all scaffold texts are committed before translation
calls.
