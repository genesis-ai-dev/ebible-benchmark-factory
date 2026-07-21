# Research contract: source-grounded candidate judge screen

## Motivation

Recall-weighted chrF-MBR passed its numeric fresh test but failed its manual
guardrail: it selected the longest candidate on 9 of 12 units and chose an
obviously repetitive Revelation 19:4 translation. Candidate diversity still
has potential—the oracle best-of-three scored 0.57 chrF above MBR—but the
selector must check source adequacy rather than target overlap alone.

## Frozen exploratory method

For each frozen three-candidate set, exact Luna receives the same 20 approved
examples, the unchanged English source, and candidates A/B/C in a deterministic
balanced permutation. Across twelve units, each candidate occupies each label
exactly four times. The judge must choose one without editing. The rubric explicitly
checks source propositions, named entities, roles, negation, number, time,
quotation, completeness, Usarufa support, and repetition. It explicitly rejects
a merely longer answer. The judge returns only one label and never sees gold.

The primary comparison is selected gold chrF minus the within-unit mean of the
three exchangeable candidates. MBR, longest, and oracle choices are diagnostics.
This is exploratory because the candidate outcomes already existed when the
method was proposed; a positive result requires fresh confirmation.

## Promising rule

Require at least +1.0 mean chrF, at least 8 of 12 positive units, fewer than
9/12 matches to the longest candidate, and no obvious repetitive or major
semantic regression in manual review. The 12 judge calls are capped at $0.05.

## Result

Pending. The exact judge prompt, candidate permutation, parent hash, and rule
are committed before judge calls.
