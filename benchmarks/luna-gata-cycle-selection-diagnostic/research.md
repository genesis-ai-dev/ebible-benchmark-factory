# Research contract: Gata' cycle-consistency selector diagnostic

Explicit target hints failed even after repeated matched alignment. This tests
a distinct mechanism: do not change the forward prompt at all. Instead,
independently backtranslate each frozen Gata' candidate into English and score
how well it reconstructs the original English source.

The backtranslator sees the Gata' candidate and the same 20 approved pairs as
the forward prompt, reversed to Gata'-to-English. It never sees the original
English source. Sentence chrF++ against that source is computed only after the
backtranslation returns. The higher-cycle-chrF candidate is selected without
editing it.

This is a post-hoc diagnostic over the two frozen candidates in each of the ten
fresh differential-lexicon units. Those candidates came from different prompts,
so this cannot establish the value of either prompt or a production selection
effect. It asks only whether cycle score contains enough signal to justify a
fresh same-prompt, exchangeable multi-candidate confirmation.

The frozen advancement rule is at least +0.75 mean forward chrF++ over a random
pair member, at least 7/10 higher-forward-chrF selections, rejection of the
known `MRK 5:2` Holy-Spirit regression, and no major selected semantic
regression on manual review. Twenty exact-Luna backtranslation calls with
reasoning off are expected to cost $0.06, with a $0.12 review ceiling.

## Result

Run `20260721T194919Z-luna-gata-cycle-selection-diagnostic-287b2526` rejected
cycle selection. Selected forward chrF++ was 34.62 versus a 35.36 random-member
expectation, a -0.74 effect with interval [-2.78, +1.02]. It selected the
higher-reference candidate 6/10 times and cost $0.062495.

It also failed the required semantic check. The backtranslator rendered the
known bad Holy-Spirit candidate in `MRK 5:2` as “evil spirit,” thereby assigning
it the higher reconstruction score. This demonstrates source reconstruction or
Bible-memory normalization rather than literal error detection. Luna
self-backtranslation does not advance to a same-prompt confirmation.
