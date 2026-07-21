# Usarufa lightweight-alignment pilot

Ten paired calls completed successfully on exact `openai/gpt-5.6-luna`, with
reasoning disabled. The five fresh baseline calls reused the byte-identical
20-example prompts from the language profile. Treatment added only automatic
correspondences learned from the same frozen 600 approved pairs.

## Quantitative result

| Arm | Mean sentence chrF++ | Mean prompt tokens | Calls |
|---|---:|---:|---:|
| Fresh baseline | 27.63 | 2,549 | 5 |
| Alignment hints | 25.79 | 2,648 | 5 |

The paired effect was **−1.84 chrF** `[−4.18, +0.18]`, bootstrap `p=.075`.
The interval is far too uncertain for a general claim, but this pilot gives no
evidence that bare lexical/subword hints improve Usarufa. Hints added 99 prompt
tokens per call on average (+3.9%). Total reported cost was $0.0301.

| Verse | Baseline | Hints | Difference |
|---|---:|---:|---:|
| Matthew 24:41 | 23.87 | 21.34 | −2.53 |
| Acts 5:37 | 29.12 | 29.70 | +0.58 |
| 1 Corinthians 3:21 | 21.50 | 19.96 | −1.54 |
| 1 John 5:11 | 40.15 | 33.81 | −6.34 |
| Revelation 20:10 | 23.51 | 24.15 | +0.64 |

Matthew had no high-confidence alignment, so its two prompts were identical.
Its −2.53 difference is model-call variation and demonstrates how unstable a
five-item lexical comparison can be.

## Manual semantic read

- **Matthew 24:41:** the 600-pair approved pool contained no defensible grain-
  mill alignment. The method therefore supplied nothing and could not address
  the original sense error.
- **Acts 5:37:** the treatment received good correspondences for Judas,
  Galilee, and generic time/quantity expressions. Those surface forms improved,
  but the rare concepts *census* and *scattered* still had no evidence. The
  underlying event remains uncertain.
- **1 Corinthians 3:21:** only *all* aligned. Interestingly, the treatment used
  the attested `yúma mamé` boasting construction rather than the earlier envy
  term, but the supplied hint cannot explain that change.
- **1 John 5:11:** both fresh outputs now preserve God giving eternal life and
  that life being in his Son. The treatment successfully used the aligned
  `áaniko` stem, but the fresh baseline did the same without help. Its lower
  treatment chrF is mostly wording, not an obvious semantic regression.
- **Revelation 20:10:** the treatment visibly recovered terms for the devil,
  beast, sulfur, false prophet, and eternity. This is the clearest positive
  mechanism result. However, it copied the target substring `abááq-w`
  literally; that incomplete form is not attested as a standalone corpus word.
  Day-and-night duration also remained unclear.

## Decision

Do **not** give the translation model bare target substrings as if they were
terminology. Luna sometimes treats an aligned stem as a complete word.

The alignment machinery is still promising as an internal retrieval signal.
The next version should use it to select and highlight **complete attested
target forms inside their full approved example sentences**. It should never
display a naked character stem. Concepts with insufficient verified evidence
should remain unhinted or receive a source-side meaning clarification; an
unsupervised aligner cannot invent reliable target terminology for words absent
from the validated pool.

This is an exploratory reused-sample mechanism test, not a production estimate.
Usarufa MetricX-QE is unvalidated, and a bilingual reviewer remains necessary.
