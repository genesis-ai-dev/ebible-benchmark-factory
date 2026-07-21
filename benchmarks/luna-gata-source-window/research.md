# Research contract: source-only English passage context

Automatically induced Gata' hints, output selectors, and same-verse bridge
translations have all failed. The bridge experiment nevertheless isolates a
safer possibility: the model may benefit from discourse context even when no
additional target-language text is trustworthy. A production translation app
always has the full source passage, regardless of whether earlier target drafts
have been reviewed.

Twelve new outcome-blind Gata' verses are selected across five New Testament
genre strata. They exclude the 600 approved examples, all 141 prior evaluation
rows, and normalized source duplicates. Selection requires three nonempty
English verses before and after the target in the same chapter, but does not
inspect those context strings or any held-out Gata' text.

Both arms use exact Luna, reasoning disabled, and the identical 20 approved
gold Gata' examples. `gold_20` retains the ordinary prompt. `source_window_3`
adds the three preceding and three following English verses, clearly labeled as
context rather than text to translate, immediately before the unchanged final
source marker. No neighboring Gata' translation, generated draft, bridge
language, dictionary, or alignment hint is supplied.

The source window is promising only if it gains at least +1.0 mean sentence
chrF++, improves at least 8/12 verses, does not worsen mean TER, and manual
review finds no major semantic regression or accidental translation of context.
This is a fresh single-language screen; a pass still requires outcome-blind
multilingual confirmation. Twenty-four calls are expected to cost $0.10, with
a $0.18 stop-and-review ceiling.

## Result

All 24 calls succeeded for $0.092832. The English window changed mean chrF++
by -0.13 `[-2.43, +2.64]`, improved only 4/12 verses, and changed TER by an
unresolved -0.93 (lower is better). No output translated the neighboring
verses, but the context caused inconsistent lexical and syntactic drift. The
fixed window fails the frozen rule; see `result.md` for manual interpretation.
