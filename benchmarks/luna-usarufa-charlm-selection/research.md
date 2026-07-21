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
