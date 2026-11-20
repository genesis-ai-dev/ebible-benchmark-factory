# Research contract: few-shot Luna verifier on the oracle pool

The oracle Best-of-N screen found a real ceiling: language-weighted gold-best
of eight independent Luna drafts beat the expected single draw by +4.44 chrF++
`[+3.64, +5.44]` on every sparse-panel language. That does not identify a
picker. This screen asks whether Luna itself can choose among those frozen
drafts without seeing gold.

## Decision

Decide whether a production multi-sample workflow should keep a Luna verifier,
or whether the extra drafts are unusable without a different selector.

## What the judge sees

The same 20 approved gold examples the generator had, the unchanged English
source, and the eight candidates under a cyclic label schedule. The held-out
target is absent. The judge returns one label and cannot edit.

This is the Usarufa source-judge method, localized only by language name and
extended from three labels to eight. A later Gata' confirmation of that method
failed at N=3 (−0.70). This screen is a different question: the same few-shot
verifier on a larger, already-diverse panel pool with a known ceiling.

## Arms

There is one paid arm. The baseline is offline: the within-unit mean of the
eight frozen candidate chrF++ scores (expected single draw). Offline
diagnostics are gold-oracle@8, chrF-MBR, longest, and always-candidate-one.

## Estimand

Equal-language-weighted mean of judge-selected chrF++ minus expected single
draw. Language is the inferential unit. Failed or unparseable choices score as
empty (chrF 0) under intent-to-treat. Smoke is three units and is not merged.

## Promising rule

Pursue a disjoint confirmation only if all of the following hold:

1. Language-weighted gain is at least +1.0 chrF++.
2. The 95% language-blocked interval is entirely positive.
3. At least 6 of 8 languages improve.

A pass still does not ship the picker. These gold outcomes existed before the
judge was proposed. A fail, especially if Gata' is again negative, is evidence
against Luna self-verification as the way to spend the known headroom.

## Cost

40 judge calls plus a 3-call smoke. Stop and review if spend approaches $1.00.
Candidates are the frozen extract
[`../../benchmark-data/luna-sparse-panel-bon-v1`](../../benchmark-data/luna-sparse-panel-bon-v1).
Do not regenerate them. Later selectors reuse that pool.

## Outcome

Full run `20260828T172309Z-luna-panel-source-judge-2180fc0b`. Smoke
`20260828T172252Z-luna-panel-source-judge-edcbf28e` is excluded.

Language-weighted judge minus expected single draw is **+0.41**
`[-0.63, +1.54]`. That is 9% of the +4.44 oracle ceiling. 6/8 languages are
positive, but only Kaiwá, Vwanji, and Assyrian Neo-Aramaic exceed +1. Gata' is
−0.55 and Usarufa is −1.14. Oracle match rate is 3/40. The promising rule
fails on effect size and interval.

**Decision:** Luna-as-verifier is not a good production selector on this pool.
Keep the drafts frozen and try a different picker. See [`result.md`](result.md).
