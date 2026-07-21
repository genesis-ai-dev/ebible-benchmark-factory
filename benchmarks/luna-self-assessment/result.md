# Luna translation self-assessment result

Run: `20260721T211432Z-luna-self-assessment-db6c270a`

Luna's self-score contained a real broad triage signal, but this small run did
not establish reliable verse-by-verse discrimination within a language. All 40
calls returned a valid score and deterministic review flag. The score's overall
Spearman correlation with held-out chrF++ was 0.62, with a two-way blocked 95%
interval of `[0.12, 0.89]`. Outputs flagged for review averaged 28.03 chrF++,
versus 40.52 for unflagged outputs, and the flag caught 7 of the 10 actual
bottom-quartile outputs.

![Luna self-assessment scores compared with held-out translation quality](../../docs/luna-self-assessment.svg)

The central limitation is visible in the right panel. After subtracting each
language's mean score and mean chrF++, the correlation fell to 0.36 and its 95%
interval crossed zero `[-0.43, 0.79]`. Mean confidence across languages also
tracked mean chrF++ (Spearman 0.67), so some of the successful aggregate signal
is Luna recognizing that one language is broadly harder for it than another.
With only five verses per language, this benchmark cannot cleanly resolve how
well Luna recognizes an unusually good or bad output in the same language.

| Diagnostic | Result |
|---|---:|
| Valid assessment schemas | 40/40 |
| Score vs chrF++, overall | ρ = 0.62 `[0.12, 0.89]` |
| Score vs chrF++, language-centered | ρ = 0.36 `[-0.43, 0.79]` |
| Score vs negative TER | ρ = 0.42 |
| Flagged / unflagged mean chrF++ | 28.03 / 40.52 |
| Bottom-quartile recall / precision | 70% / 43.75% |
| Self-score range / median | 28–96 / 72 |
| Added-schema chrF++ change vs frozen parent | +1.33 `[-0.74, +3.96]` |
| Reported OpenRouter cost | $0.164836 |

Score quartiles were directionally ordered: their mean chrF++ values were
24.70, 34.31, 34.51, and 48.57 from lowest to highest confidence. The nearly
flat middle two quartiles are another warning against interpreting 0–100 as a
calibrated acceptance probability.

Surface inspection found large model/metric disagreements, but could not turn
them into verified translation errors. Luna assigned 78 to the Kaiwá rendering
of 1 Corinthians 3:21 at only 7.83 chrF++. The candidate is much shorter than
the unusually expansive reference while still visibly preserving the source's
two-clause shape, so this could be genuine overconfidence, an edition/alignment
effect, or both. Luna similarly assigned 95 to Assyrian Neo-Aramaic on the same
verse at 36.18 chrF++, about 18 points below that language's five-verse mean,
even though candidate and reference visibly share substantial material. At the
other end, Usarufa Acts 5:37 received 28 at 26.95 chrF++, close to the
language's 28.50 mean. These cases reinforce that this benchmark measures
self-estimation of automatic reference agreement; it cannot establish true
translation calibration without bilingual judgments.

The assessment contract did not measurably degrade the translations. Mean
chrF++ was 1.33 points higher than the frozen parent outputs, but the paired
interval included zero. This is evidence against a large prompt side effect,
not evidence that asking for self-assessment improves translation.

The preregistered composite rule did not pass because it required the
within-language interval's lower bound to exceed zero. The useful conclusion is
therefore narrower: Luna can prioritize broad review risk across this mixed
language batch, but its score should not yet be treated as a calibrated quality
estimate or as a safe substitute for review. A focused follow-up should use
more verses per language and test calibration against bilingual human accept /
revise judgments rather than only single-reference metrics.
