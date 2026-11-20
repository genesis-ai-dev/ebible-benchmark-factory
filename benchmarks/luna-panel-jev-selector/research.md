# Research contract: Jev selector on the frozen 8-draw pool

Luna listwise self-judgment recovered +0.41 of a +4.44 oracle ceiling.
chrF-MBR recovered +1.21 without a model. This screen asks whether TypeSafe
Jev, used as a System One judge rather than a generator, can pick among the
same frozen drafts.

## Decision

Decide whether a gold-blind Jev adequacy score is a production picker for
multi-sample Luna drafts on this panel.

## What Jev sees

The English source, the same 20 approved examples the generator had, the
target-language name, and the eight candidate strings. Held-out gold is
absent. One `jev-1.13.0` call per unit asks eight parallel Nouls: is
`candidate_k` an adequate translation of `source` into the named language,
supported by the examples, without omission or invention? Code selects the
highest noul. Ties take the lowest candidate number.

A listwise Choice among the eight is recorded as a diagnostic only.

## Estimand

Equal-language-weighted mean of Jev-selected chrF++ minus the within-unit
expected single draw. Language is the inferential unit. Failed calls score
as empty. Smoke is three units and is not merged.

## Promising rule

Pursue a disjoint confirmation only if the language-weighted gain is at
least +1.0 chrF++, the 95% language-blocked interval is entirely positive,
and at least 6 of 8 languages improve.

This screen is exploratory: gold outcomes on this pool already exist.
Do not regenerate candidates.

## Outcome

Full run `20260917T180043Z-luna-panel-jev-selector-jev`. Smoke
`20260917T180036Z-luna-panel-jev-selector-smoke` is excluded.

Language-weighted noul-argmax minus expected single draw is **−0.05**
`[-1.18, +1.15]`. 5/8 languages improve. The listwise Choice diagnostic is
+0.52 `[-0.55, +1.60]`. Both fail the promising rule. chrF-MBR on the same
pool remains +1.21.

**Decision:** Jev is not a production auto-picker here. Low Choice confidence
(mean 0.24) supports showing a shortlist to the user instead. See
[`result.md`](result.md).
