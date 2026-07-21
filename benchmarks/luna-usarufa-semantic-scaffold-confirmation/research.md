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

The design and all scaffold texts were frozen in commit `c6e75f4` before
translation calls. All 20 calls succeeded for $0.049244. The contemporaneous
baseline averaged 28.21 sentence chrF++, while the semantic-scaffold arm
averaged 26.94: a paired change of **−1.27**, with 95% bootstrap CI
`[-3.26, +0.74]`. Only 2 of 10 verses improved. BLEU (−0.18), TER (+1.59;
lower is better), and capped word edits (+0.60; lower is better) all moved in
the unfavorable direction. The scaffold added only 64.3 prompt tokens on
average, so excessive prompt length is not a compelling explanation.

The frozen advance rule is not met. The clearest surface gain was Acts 5:26
(+5.23), but most verses were flat or worse. In 2 Thessalonians 3:2 (−8.16),
the scaffold treatment appears to turn the source request “Pray that we may be
delivered” into quoted/declarative material, a role and mood regression. In
Acts 25:22, the treatment uses the corpus form associated with Paul where the
source participant is Festus, while the baseline preserves the reference's
Festus form more closely. Those cases show that clarifying English meaning
does not solve target lexical and grammatical realization.

**Decision:** failed isolation test. Do not advance this scaffold mechanism to
a new language. The earlier negative combined-aid result cannot be attributed
only to its alignment layer; the source paraphrase is independently unstable.
The next direction should test a materially different, language-agnostic
method: matched-context differential evidence that estimates target forms from
frequency changes between source-term-positive and context-matched control
verses, preserving full bilingual examples rather than injecting bare stems.
