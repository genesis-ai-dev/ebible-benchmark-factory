# Research contract: coverage-gated structured aids

## Motivation

On the five development verses, indiscriminate concordance hurt a fully covered
1 John prompt but helped gap-heavy Acts and Revelation. A post-hoc policy that
kept the baseline when every content word occurred in the 20 retrieved source
examples and used the combined aid when at least one content word was absent
would have scored +2.91 mean chrF. This is a hypothesis, not evidence, because
the gate was discovered after seeing those outcomes.

## Fresh confirmation design

Ten new Usarufa verses are selected using source text only: two each from the
Gospels, Acts, Pauline letters, general epistles, and Revelation. Every verse
has at least one non-function-word exact coverage gap after frozen 20-example
branching retrieval. Selection excludes all historical evaluation source
groups and the five development verses.

Compare:

1. `baseline`: the ordinary 20 approved examples.
2. `coverage_gated_aid`: preserve the identical 20 examples and final source;
   add a frozen source-only semantic scaffold, explicitly list uncovered source
   terms, and add high-confidence complete-form contextual concordance for the
   verse's supported companion terms. The gate is verse-level: the development
   policy that yielded +2.91 activated the whole combined aid when any gap was
   present and left fully covered prompts untouched.

Preflight confirmed that every selected gap term is absent from the entire
600-pair pool, not merely its top 20 retrieval. Direct aligned evidence for
those terms is therefore impossible; the scaffold supplies source meaning for
the gaps while concordance reinforces related terms the corpus does contain.

To prevent a repeat of the earlier bad-stem failure, concordance candidates are
shown only when two independent aligners agree: the hybrid IBM/subword method
must recover a complete attested form, and eflomal's Bayesian HMM+fertility
model must align a compatible complete form in both forward and reverse
directions at least twice. This cross-aligner filter and its frozen support file
were fixed before translation calls.

All ten scaffolds passed manual source-fidelity preflight and cost $0.004205.
The frozen prompt build produces 20 valid paired trials. The HMM agreement
filter removes the visibly incorrect apostle and help mappings while retaining
supported forms such as Christ, answered, Paul, hand, faith, fear, and Moses.

The target reference does not participate in selection, gap detection,
retrieval, scaffold generation, or alignment. Scaffolds are generated and
manually checked before translation calls.

## Success rule

The gate is promising if the paired mean chrF gain is at least +2 on these ten
fresh items without obvious new semantic failures, or if manual inspection
shows at least four major source-coverage repairs with no more than one major
new failure. This is a single-language confirmation; multilingual validation
would still be required before a default policy.

## Result

The 20 translation calls completed for $0.059089. Mean sentence chrF fell from
27.96 to 26.46: paired −1.49 with a 95% bootstrap interval of
`[−4.20, +1.05]`. The treatment improved three of ten verses (Mark 14:61
+4.55, Luke 24:11 +2.48, 2 Thessalonians 3:17 +3.59), was effectively flat on
Revelation 3:15, and degraded six, most severely Revelation 11:16 (−9.60).
It fails both success rules. Coverage gating and cross-aligner agreement reduce
obvious bad hints, but do not make sentence-external target forms safe.
