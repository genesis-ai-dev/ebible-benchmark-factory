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
