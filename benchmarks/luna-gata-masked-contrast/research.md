# Research contract: source-only masked contrast retrieval

## Motivation

Earlier target-form alignment aids failed on Usarufa: even complete attested
forms encouraged copying without reliable syntax or sense. A separate audit
also found that the repository's simple lexical tokenizer splits Odia words at
combining marks, so applying that aligner unchanged to Gata' would not really
be language agnostic.

This experiment instead implements the core of Daniel's leave-one-word-out
idea without extracting any target word. For a query phrase, remove the phrase,
find an approved source containing it whose remaining context is closest, then
find the closest approved source that lacks it. Show the model both complete
gold translation rows under WITH and MATCHED WITHOUT labels. The model must
infer the target-side difference and adapt it; target text never affects pair
selection or score.

## Comparison and gate

Ten new Gata' verses are source-only selected, two per New Testament genre.
They exclude the 600 approved rows, every prior repository evaluation row, and
normalized source duplicates. The applicability gate requires three evidence
pairs under frozen thresholds. This estimates performance when the method can
actually run; it is not an unconditional all-verse estimate.

Three contemporaneous exact-Luna arms use reasoning off and temperature
omitted:

1. `gold_20`: ordinary 20-example baseline;
2. `gold_26`: the first 26 examples from the same branching retrieval, serving
   as the primary equal-row-count control;
3. `masked_contrast`: the identical first 20 examples plus three source-only
   WITH/WITHOUT pairs (six unique approved rows).

The primary estimand is masked contrast minus ordinary gold 26. Thus a win
cannot be explained merely by receiving six more parallel examples. Prompt
tokens and cost are reported because the contrast labels add overhead.

## Frozen screen rule

Call the method promising if it beats gold 26 by at least +1.0 mean sentence
chrF++, improves at least 7/10 units, does not worsen mean TER, and manual
review finds no more major semantic regressions than gold 26. This is a
single-language, applicability-gated mechanism screen; a positive result must
still pass a fresh cross-language confirmation.

Thirty calls are expected to cost about $0.16, with a $0.28 review ceiling.

## Result

The complete run `20260721T191503Z-luna-gata-masked-contrast-ed73dcda` rejected
the method. Mean chrF++ was 39.09 for gold 20, 38.77 for gold 26, and 38.60 for
masked contrast. The primary masked-minus-gold-26 effect was -0.17 with a 95%
unit-bootstrap interval of [-1.73, +1.38], and only 4/10 units improved. Mean
TER was 0.83 points better than gold 26, but its interval [-1.10, +2.91]
included worsening.

The contrasts were not an economical substitute: they used 5,246 mean prompt
tokens, versus 4,955 for the equal-row-count control and 3,844 for gold 20.
All 30 exact-Luna calls succeeded with reasoning off; seven needed tag-format
repair only. The run cost $0.171876.

Manual review also failed the safety rule. There were useful local changes,
but `ROM 15:18` shifted obedience toward faith, and `REV 14:3` badly corrupted
144,000. The result rejects complete WITH/WITHOUT rows as a prompt aid on this
screen. It motivates a distinct, explicitly post-hoc development experiment:
distill compact target forms from the frozen pairs and retain a form only when
it is literally attested in its approved positive translation.
