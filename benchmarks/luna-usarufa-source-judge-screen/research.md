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

The exact prompt and balanced label schedule were frozen in commit `d2a9a9e`.
All 12 judge calls succeeded and cost $0.034710. The expected single-draw mean
was 25.59 chrF++; the source-grounded choices scored 26.63: **+1.04**, with a
unit-bootstrap interval of `[+0.14, +1.77]` and 11 of 12 positive units. The
judge matched the gold-best candidate 6/12 times, versus 4/12 for MBR, and
matched the longest candidate only 5/12 times, versus MBR's 9/12.

Crucially, it rejected MBR's repetitive Revelation 19:4 candidate, selected
the more concise candidate one, and also rejected the repetition-heavy
Galatians 3:11 MBR choice. Its one negative unit was Revelation 19:4 by chrF
(−2.98 versus the candidate mean), which is expected when the metric rewards
the degenerate longer candidate. Manual review therefore agrees with the
selector more than the lexical score on the exact failure this method targets.

The judge chose underlying candidate one on 10/12 units and candidate three on
two. Candidate labels were exactly balanced, so this is not an A/B/C position
artifact. On the two departures—Acts 9:7 and Romans 14:13—candidate three beat
candidate one by +6.22 and +4.28 chrF, respectively. Consequently the judge
also improves over always taking candidate one by +0.87 mean chrF; the
bootstrap interval includes the zero boundary because ten units are ties.

**Decision:** passes the frozen promising rule. This remains exploratory
because candidate gold outcomes existed before the judge method was proposed.
The next action is a fully outcome-blind end-to-end confirmation on a different
low-resource language: generate three new candidates, freeze their balanced
judge prompts without inspecting gold scores, then adjudicate and evaluate.
