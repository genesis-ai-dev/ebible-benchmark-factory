# Research contract: Usarufa target-character-LM selection

Previous reference-free selectors failed because they either rewarded length
and repetition or could not judge source adequacy. This experiment tests a
different signal: target-language conformity. A character 5-gram model is
trained on the 600 approved Usarufa translations and chooses the highest mean
smoothed log-probability candidate among three byte-identical Luna draws. It
uses no held-out reference, English source, external model, dictionary, or
language-specific rule at selection time.

The method was proposed after candidate gold outcomes already existed. On the
twelve-unit Usarufa discovery set it gained +1.28 chrF++ over the within-unit
expected single draw, with interval `[+0.91, +1.74]`, 12/12 positive units,
TER 2.48 better, and only 3/12 longest-candidate matches. Manual review found
that it avoided the most visibly repetitive Revelation 19:4 candidate. The
same frozen selector scored -0.29 chrF++ on ten existing Gata' trios. The
mechanism is language-agnostic, but any claim is therefore explicitly limited
to Usarufa unless later languages confirm it.

This confirmation freezes order 5, additive smoothing alpha 0.1, Unicode NFC,
case-folding, whitespace collapse, per-character mean log probability, and
earliest-candidate tie-breaking. These hyperparameters were chosen before the
offline outcomes were calculated; no neighboring order or alpha is screened.
Twelve new source-only-selected verses exclude the approved pool, every prior
or historical evaluation row, and normalized source duplicates. Each receives
three exact-prompt Luna translations with the ordinary twenty retrieved gold
examples and reasoning disabled.

Confirm for Usarufa only if selection gains at least +0.75 mean chrF++, the 95%
paired unit-bootstrap interval is entirely positive, at least 8/12 units
improve, mean TER does not worsen, longest-candidate matches do not exceed
6/12, no selected output introduces foreign-script letters, and manual review
finds no major semantic or repetition regression. All criteria are
conjunctive. Thirty-six calls are expected to cost $0.09, with a $0.16
stop-and-review ceiling. A failure closes this selector as currently defined;
no post-hoc n-gram-order tuning follows.

## Result

All 36 exact-Luna calls succeeded for $0.079664. The target-only selector
scored -0.29 chrF++ relative to the expected single draw, with interval
`[-1.55, +0.87]`, only 5/12 positive units, and TER 4.11 worse. It selected the
longest candidate 5/12 times, remained script-pure, and selected one output
with a token repeated four times. It therefore fails both the numeric and
manual safeguards.

The run exposed a corpus-quality issue independent of the selector:
Revelation 13:3 has the literal Usarufa reference `missing?`. The predeclared
intent-to-treat result retains the unit. A transparent post-hoc sensitivity
analysis excluding it remains negative at -0.31 chrF++ `[-1.69, +0.94]`,
5/11 wins, and TER 4.49 worse, so the flaw cannot change the decision. The
frozen character-5-gram selector is rejected; no order or smoothing search is
performed.
