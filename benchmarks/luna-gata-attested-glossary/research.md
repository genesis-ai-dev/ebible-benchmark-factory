# Research contract: compact attested contrast glossary

The direct six-row contrast intervention failed. This post-hoc refinement keeps
the source-only pair selection but removes all six complete parallel rows from
the translation prompt. A frozen induction stage proposed a short target span
for each English focus; deterministic code kept only compact contiguous spans
literally present in the corresponding approved WITH translation. It accepted
28 of 30 proposals, with two model skips. All accepted spans were also absent
from their matched negative translation.

Ten paired development units compare:

1. `gold_20_fresh`: a new contemporaneous call with the same frozen 20 approved
   retrieved examples;
2. `attested_glossary`: the byte-identical 20-example construction plus only a
   compact list of English focuses and attested Gata' spans.

The glossary is explicitly fallible. Luna is told to use a form only if its
sense fits, adapt grammar when needed, and ignore it otherwise. No contrast
source or target row and no held-out Gata' reference appears in either final
translation prompt.

The primary estimand is paired sentence chrF++, glossary minus the fresh
gold-20 baseline. Call the direction promising if it reaches +1.0 mean chrF++,
improves at least 7/10 units, does not worsen mean TER, and manual review finds
no additional major semantic regressions. Because prior outcomes on all ten
units were inspected while developing this refinement, even a pass is only a
mechanism screen and requires an outcome-blind cross-language confirmation.

Twenty translation calls are expected to cost $0.11; including the already
completed $0.018763 induction stage, the workflow estimate is $0.13 with a
$0.22 stop-and-review ceiling.

## Result

Run `20260721T192607Z-luna-gata-attested-glossary-fc7f7f21` rejected the
method. Fresh gold 20 averaged 39.24 chrF++, while the glossary averaged 37.32:
-1.92 with a 95% unit-bootstrap interval of [-5.67, +1.66]. Only 5/10 units
improved, and mean TER worsened by 4.83 points `[-12.36, +1.83]`. The 20 calls
cost $0.061775; the full workflow including induction cost $0.080538.

The glossary was compact—only 133 additional mean prompt tokens—but manual
review found the anticipated confidence problem. Literal single-pair forms
encoded the wrong sense for `kept`, `away`, and `evil`, and several forms
carried incompatible morphology from their evidence sentence. Attestation is
therefore necessary for provenance but insufficient for semantic alignment.
The single-pair glossary direction is closed. A future variant must require
repeated differential evidence across several positive occurrences and matched
controls before exposing any target signal.
