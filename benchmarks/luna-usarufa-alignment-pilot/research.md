# Research contract: lightweight alignment hints for Usarufa

## Decision

Determine whether a dependency-free, corpus-only lexical alignment layer is
promising enough to confirm across fresh verses and additional languages.

## Frozen pilot design

Use the five Usarufa verses already inspected in the Luna language profile and
the same 20 branching-retrieved approved examples. Make fresh contemporaneous
calls to exact `openai/gpt-5.6-luna`, with reasoning disabled and temperature
omitted:

- baseline: byte-identical prompt to the completed Luna profile;
- treatment: the same prompt preceded by conservative lexical hints learned
  from the frozen 600-pair approved pool.

The aligner is a hybrid of bidirectional IBM Model 1 and contextual subword
association. IBM-1 supplies repeated whole-word correspondences. The contextual
layer compares English
one-to-three-word phrases with Unicode character substrings found inside target
words, allowing stable stems to survive target-side inflection. A candidate
must co-occur in at least two approved verses, cover at least 70% of the
source-phrase occurrences, have at least 10% reverse precision, and pass the
frozen geometric-mean confidence threshold. Longer contextual source phrases
supersede contained unigrams, and duplicate target stems are suppressed.
For tied associations, an attested whole target token is preferred to a
word-internal substring. A candidate's best query-term ownership score must be
at least 70% of its best source-term ownership score, allowing legitimate
polysemy while rejecting unrelated co-occurrence artifacts.
English coordinating conjunctions cannot occur inside a mined phrase,
preventing incidental phrases such as “life and” and confounded repetitions
such as “forever and ever.” Common English function words are excluded as
standalone hints; this source-side filter contains no Usarufa knowledge. It uses no
Usarufa dictionary, morphological rules, pretrained multilingual encoder, API,
or evaluation reference. All five evaluation rows are outside the training
pool. The prompt describes hints as fallible evidence rather than definitions.

## Estimand and interpretation

Primary: paired mean sentence chrF++ difference, treatment minus fresh
baseline. A +2 chrF change is the practical reference threshold. Per-verse
effects and a manual semantic audit of the previously identified errors are
secondary.

Five reused verses are deliberately a mechanism pilot, not a generalization
sample. Statistical intervals will be extremely wide and lexical metrics may
miss valid paraphrases. A positive result only promotes the method to a fresh,
multilingual confirmation; it cannot establish a production default.

## Cost gate

Ten calls are projected at approximately $0.03, with a $0.06 stop-and-review
ceiling. The alignment computation is local and deterministic.

## Status

The initial IBM-1 preflight was inspected before any model calls and rejected
because it emitted function-word alignments and collapsed contextual phrases
such as “his Son” into the distinct “Son of Man” construction. The contextual
subword method and thresholds above were frozen in response. No Usarufa mapping
was manually added, removed, or corrected, and no translation outcome had been
generated or inspected when this amendment was made.

## Results (added after execution)

The immutable run is
`benchmark_results/20260721T160241Z-luna-usarufa-alignment-pilot-e4763bd7`.
All ten calls completed on exact `openai/gpt-5.6-luna` with zero reasoning
tokens. Fresh baseline averaged 27.63 sentence chrF++ and alignment hints
averaged 25.79. The paired effect was −1.84 `[−4.18, +0.18]`; total reported
cost was $0.0301.

Manual inspection found a real but unsafe mechanism: the Revelation treatment
restored several missing content terms, yet Luna copied the incomplete aligned
stem `abááq-w` as if it were a complete word. Matthew received no hint because
the approved pool contained insufficient evidence, and its identical prompts
varied by −2.53 chrF across calls. Both fresh 1 John outputs were semantically
strong despite a −6.34 lexical treatment difference.

Decision: reject bare target-substring injection. Preserve alignment as a
candidate internal retrieval signal, but any follow-up must surface only full
attested target forms in their complete approved example contexts.
