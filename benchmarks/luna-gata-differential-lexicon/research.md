# Research contract: repeated matched differential lexicon

Single-pair target attestation failed because it preserved wrong word senses
and context-specific morphology. This experiment operationalizes the stronger
leave-one-focus-out idea across repeated corpus evidence.

For each possible source focus, the algorithm removes that focus from the
held-out English query and ranks approved WITH-focus verses by residual-context
similarity. Each selected WITH row receives a unique, source-similar WITHOUT
control. Only after all row identities are fixed does the algorithm compare
Unicode-safe target surface strings. A signal must recur in at least three
WITH translations, meet the frozen recall, matched-control, global-precision,
lift, query-similarity, and score gates, and appear in at most 15% of background
approved rows. It may be an exact surface token or a shared stem-like prefix.

The ten evaluation verses are new and outcome-blind: two per New Testament
genre stratum, excluding the 600 approved rows, every prior repository
evaluation row, and normalized source duplicates. Selection uses only the
English evaluation source, the approved parallel pool, and target availability;
the held-out Gata' translations are never read. Every selected unit has exactly
one gated signal.

The paired arms use identical 20-example approved prompts. Treatment adds one
compact statistical clue with its WITH/control counts and attested forms. Luna
is told that meaning and normal morphology override the clue. The frozen success
rule is +1.0 mean sentence chrF++, at least 7/10 positive units, no mean TER
worsening, and no additional major semantic regressions on manual review.

This is a fresh single-language, applicability-gated mechanism confirmation,
not a general low-resource claim. Twenty exact-Luna calls with reasoning off
are expected to cost $0.07, with a $0.14 stop-and-review ceiling.

## Result

Run `20260721T194051Z-luna-gata-differential-lexicon-35685941` rejected the
method. Gold 20 averaged 35.79 chrF++ and differential lexicon 34.93, a -0.86
effect with 95% unit-bootstrap interval [-4.82, +3.05]. Only 5/10 units
improved. TER moved favorably by 1.66 points, but its interval
[-4.07, +7.47] was unresolved. All 20 exact-Luna calls succeeded and cost
$0.082559.

Manual review failed the safety criterion. Most clearly, the statistically
valid generic `spirit` stem caused Luna to replace a correct `unclean spirit`
baseline with `Holy Spirit` on `MRK 5:2`. Thus repeated matched association can
solve provenance and reduce alignment noise while prompt exposure still
creates harmful semantic anchoring. Explicit automatically induced target
hints are closed pending a materially different safety mechanism.

## Reference-free MetricX selector diagnostic

The same 20 stored outputs were scored offline with MetricX-24 Hybrid-QE using
only English source and Gata' candidate. It caught the unclean-to-Holy-Spirit
regression, but chose the higher-reference candidate only 5/10 times and gained
just +0.43 forward chrF++ over the within-pair random expectation. This does not
justify a larger paid MetricX candidate-generation run. The preserved
reference-free evidence and decision are in
`../luna-gata-metricx-selection/result.md`.
