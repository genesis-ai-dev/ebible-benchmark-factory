# Research contract: outcome-blind Gata' source-judge confirmation

## Why this is confirmatory

The source-grounded selector was developed on frozen Usarufa candidates and
passed its exploratory rule. This benchmark changes both language and candidate
set. Gata' is a sparse-resource Austroasiatic language written in Odia script.
Ten new source-only-selected verses exclude every prior repository evaluation.

The 30 candidate calls were generated after their design was committed. Before
opening any candidate score or translation comparison, the result was hashed,
one purely mechanical empty-tag recovery was frozen by raw-output hash, and
this exact judge design was committed. Thus neither candidate quality nor gold
outcomes can influence candidate order, rubric, or decision rule.

## Frozen judge

Exact Luna receives the same 20 approved examples, the English source, and the
three generated candidates under a near-balanced A/B/C schedule. The prompt is
identical to the Usarufa screen except for replacing the language name with
Gata'. It checks semantic roles, entities, negation, number, time, quotation,
completeness, language support, and repetition; it cannot edit. Gold is absent.

## Decision rule

Confirm if judge selection exceeds the within-unit expected single draw by at
least +0.75 chrF++, its 95% unit-bootstrap interval is entirely positive, at
least 7 of 10 units improve, it matches the longest candidate no more than
6/10 times, and manual review finds no obvious repetitive or major semantic
regression. Candidate-one, MBR, longest, oracle, and cost are diagnostics.

## Result

All ten judge calls succeeded. Only after their choices were frozen were the
candidate scores computed, including the mechanically recovered candidate.
The expected single-draw mean was 33.44 chrF++, while the judge-selected mean
was 32.74: **−0.70**, with unit-bootstrap CI `[-1.79, +0.11]` and only 3 of 10
positive units. Against candidate one, the judge was −1.53
`[-2.86, −0.40]`. It selected the gold-best candidate just once.

The failure is not the old length pathology: judge choices matched the longest
candidate only 2/10 times, and candidate numbers were selected 3, 3, and 4
times under the near-balanced label schedule. Instead, exact Luna could not
reliably assess adequacy among very similar Gata' candidates. The largest loss,
Revelation 11:2 (−4.95 versus the candidate mean), selected a form with much
lower reference agreement than both alternatives. Romans 11:9, Revelation
18:17, and John 11:13 also selected below-mean candidates.

The ten judge calls cost $0.047162; combined with candidate generation, the
workflow cost $0.151549. The frozen confirmation rule fails on effect size,
interval, positive-unit count, and manual/diagnostic confidence.

**Decision:** source-grounded self-adjudication is not a confirmed
cross-language improvement. The Usarufa screen was language-specific. A
bounded remaining hypothesis is that a stronger model can adjudicate the same
frozen candidate sets even when Luna cannot; the exact same prompt and schedule
can be screened with Fable without regenerating candidates.
