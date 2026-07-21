# Research contract: same-verse bridge-language context

Explicit target hints caused semantic anchoring, while post-hoc MetricX and
cycle selectors failed. This experiment gives Luna an independent translation
of the same source verse before it generates Gata'. Unlike an induced glossary,
the bridge contains a complete human translation but no guessed Gata' form.

Ten new outcome-blind Gata' verses are sampled two per New Testament genre,
excluding the 600 approved examples, 131 prior evaluation rows, and normalized
source duplicates. Every row has aligned Odia and Hindi bridge translations.
Selection used bridge availability, not bridge content, and never read the
held-out Gata' target.

Three contemporaneous exact-Luna arms use the identical 20 approved Gata'
examples:

1. `gold_20`: English source only;
2. `odia_bridge`: the same-verse high-resource regional translation in the same
   Odia script as Gata';
3. `hindi_bridge`: the same-verse high-resource translation in a different
   script.

Each bridge is explicitly labeled non-Gata', subordinate to the English
source, and not to be copied. The two bridge arms distinguish possible regional
or same-script utility from generic multilingual semantic paraphrase and expose
copy risk.

A bridge is promising if it gains at least +1.0 mean sentence chrF++, improves
at least 7/10 units, does not worsen mean TER, and manual review finds no major
semantic regression or bridge copying. This is a fresh single-language screen;
a pass requires multilingual confirmation. Thirty calls are expected to cost
$0.12, with a $0.22 stop-and-review ceiling.

## Result

All 30 calls succeeded for $0.113876. Odia changed chrF++ by -3.26
`[-6.34, -0.49]`, with 2/10 positive units and worse TER. Hindi changed chrF++
by -0.33 `[-1.75, +1.09]`, with 4/10 positive units and an unresolved +0.90
TER improvement. The Odia outputs moved slightly toward the same-script bridge
without wholesale copying, and an Odia cross-edition line-boundary mismatch
demonstrated an additional operational risk. Neither bridge is promising; see
`result.md` for the per-verse interpretation.
