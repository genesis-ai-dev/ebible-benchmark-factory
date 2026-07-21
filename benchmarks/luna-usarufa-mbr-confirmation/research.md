# Research contract: fresh three-draw chrF-MBR confirmation

## Motivation

Three preexisting exact-prompt Luna draws on the ten discovery verses allowed
a free post-hoc screen. Reference-free chrF-MBR scored +1.88 over the expected
single draw, improved all ten units, and selected the gold-best candidate on
9 of 10. A longest-output control gained only +0.62. This is the first clearly
promising direction after alignment hints, contextual concordances, a grammar
guide, source decomposition, and second-pass review failed to confirm.

## Frozen method

Generate three independent outputs from the byte-identical ordinary prompt:
20 approved gold examples and the unchanged final English source. For each
candidate, calculate mean sentence chrF++ with the other two candidates treated
as pseudo-references. Select the highest-utility candidate; ties go to the
earliest candidate. This is minimum-Bayes-risk decoding with a sample-based
utility. Selection sees no English source, gold target, target-language corpus,
dictionary, alignment, model critique, or language-specific rule.

The primary comparator is each unit's mean gold chrF++ across the three
exchangeable candidates, which estimates a uniform random single draw without
privileging an arbitrary request label. Selection is completed before gold
scores are read. Candidate one is a secondary, production-intuitive baseline.

## Fresh split and controls

Twelve new Usarufa verses are selected from source metadata and English length
alone: three Gospels, two Acts, three Pauline, two General Epistles, and two
Revelation. They exclude the approved pool, all historical evaluation indices,
all discovery verses, and normalized source duplicates of those rows. No
translation output or target content influenced selection.

Exact `openai/gpt-5.6-luna` is used with reasoning disabled and temperature
omitted. The runner randomizes all 36 calls. The selector implementation,
evaluation indices, selection manifest, retrieval policy, and all hashes are
frozen before calls.

## Confirmation rule

Confirm only if MBR exceeds the expected single draw by at least +1.0 chrF++,
the 95% unit-bootstrap interval is entirely positive, at least 8 of 12 units
improve, and manual review finds no major semantic regression hidden among the
largest measured gains. Report the oracle and longest-output controls, but do
not use them for the decision. A confirmed result remains single-language and
must pass an outcome-blind second-language test before a general recommendation.

The known tradeoff is three model calls per verse. With cheap Luna calls this
is affordable for the experiment, but quality gain per dollar must be reported.

## Result

Pending. This research contract and executable design are committed before any
candidate call.
