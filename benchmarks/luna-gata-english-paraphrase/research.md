# Research contract: same-verse English source triangulation

Foreign-language same-verse bridges and a fixed English passage window did not
improve Luna's Gata' output. A more direct source-only mechanism remains:
provide a second human English rendering of the exact verse. This can expose an
alternate phrasing of difficult semantics without injecting any foreign or
guessed Gata' form.

Ten new outcome-blind Gata' verses are selected from Gospels, Acts, Pauline
letters, and General Epistles. They exclude the 600 approved examples, 409
unique prior or historical evaluation indices, and normalized source
duplicates. Selection requires usable aligned FBV and PEV rows but never
inspects those strings or the held-out Gata' target. PEV has no usable
Revelation rows, so this screen makes no claim about that stratum.

All three arms use exact Luna, reasoning disabled, and identical 20 approved
gold Gata' examples. `gold_20` is unchanged. `fbv_reference` adds the aligned
FBV English rendering as a conservative alternate. `pev_paraphrase` adds the
more explicit PEV corpus paraphrase. Both prompts say that the final ULB source
is authoritative and prohibit adding explanation absent from it.

An alternate is promising only if it gains at least +1.0 mean sentence chrF++,
improves at least 7/10 verses, does not worsen mean TER, and manual review finds
no major semantic regression or explanation copied beyond the authoritative
source. This is a fresh single-language screen; a pass requires outcome-blind
multilingual confirmation. Thirty calls are expected to cost $0.12, with a
$0.22 stop-and-review ceiling.

## Result

All 30 calls succeeded for $0.113349. FBV failed at -1.27 chrF++ with 3/10
wins. PEV gained +2.72 `[-1.49, +6.44]` with 7/10 wins and no explanatory
addition in manual review, but mean TER worsened by 0.22 and one output
contained a stray Bengali character. PEV narrowly misses the composite frozen
rule while clearing its practical chrF++ and win-count components. It advances
to a larger fresh PEV-only confirmation; FBV does not.
