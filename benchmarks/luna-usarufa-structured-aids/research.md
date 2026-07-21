# Research contract: structured aids beyond ordinary few-shot examples

## Mission

Find a reusable, target-language-agnostic information structure that improves
Luna's Usarufa translations beyond simply increasing the number of complete
few-shot examples.

## Candidate mechanisms

1. **Masked-context full-form concordance.** Begin with automatic statistical
   alignments, remove the focal English phrase from both the query and each
   candidate source verse, and rank the remaining contexts by TF-IDF cosine.
   Surface only complete attested target words inside their full approved
   source-target sentence. Never expose a naked target substring.
2. **Source-only semantic scaffold.** Ask exact Luna, without translation
   examples or any target text, to decompose each English source into explicit
   propositions and disambiguate likely English senses. Freeze these scaffolds
   before any treatment translation. This can provide information even when a
   target term never occurs in the approved pool.
3. **Combined aid.** Supply both structures to test whether source meaning and
   target lexical evidence are complementary.

## Planned comparison

Use the same five inspected Usarufa verses, exact 20 approved examples, exact
`openai/gpt-5.6-luna`, reasoning disabled, and temperature omitted. Run four
fresh contemporaneous arms: baseline, contextual concordance, semantic
scaffold, and combined. This is 20 translation calls plus five small source-
analysis calls.

Primary quantitative diagnostic is paired sentence chrF++; manual semantic
inspection of the known failure modes is equally important because Usarufa has
no validated neural evaluator here. A candidate is promising if it improves
mean chrF by at least two points without creating new manual semantic or
morphological failures, or if it clearly repairs at least two preidentified
major errors without degrading the others.

## Claim boundary

This is iterative mechanism development on five reused verses. It can identify
a direction worth fresh multilingual confirmation, not establish a production
default. The semantic scaffold adds a model call and must be evaluated on cost
as well as quality.

## Status

The design and second scaffold batch were frozen before making any treatment
translation calls. The first five-scaffold batch was rejected because the
1 Corinthians scaffold added unstated implications and benefits; the generic
generation prompt was tightened and all five items were regenerated. Manual
preflight accepted the second batch. The two batches cost $0.004515 in total;
only the accepted batch is an experimental input.

Concordance preflight also found and fixed a generic ranking error before any
translation calls: masked-context cosine now selects the best occurrence
within each focus expression, while the aligner's confidence order ranks
different focuses. Cross-query cosine values are not treated as calibrated.

The 20-call run completed for $0.058906. Relative to the 27.71 fresh baseline,
mean sentence chrF was −0.61 for concordance, +0.69 for semantic scaffold, and
−1.22 for their combination. The semantic scaffold moved three of five verses
up, but not enough to meet the success rule. Concordance repaired the names and
rare Revelation terms it could observe, yet badly degraded 1 John, consistent
with target-form copying that ignores syntactic role or inflection. No arm is
accepted as a solution; source-grounded second-pass review is the next frozen
mechanism test.
