# Research contract: Jev as a wreck flagger

Best-of-N picking failed. This screen asks whether Jev can do the job
TypeSafe is built for: flag a wrecked verse and leave a real one alone.

## Decision

Decide whether a gold-blind Jev intact-Noul can auto-flag omit, typo, or
same-script wrong-language failures before a translator sees the draft.

## What Jev sees

The English source, the candidate, the named language, and eight approved
examples from other published verses. The unpublished gold of the evaluation
verse is absent. One `jev-1.13.0` call asks four parallel Nouls. Code flags
when `intact` is below 0.5. Failed calls do not flag.

L0003 is scored on the same units as a no-model baseline. Wrong-verse copies
are out of scope: code already catches them.

## Slice

Frozen extract `gold-corruption-jev-anomaly-v1`: 8 Latin-script languages
from `gold-corruption-confirm-v1` (unused when L0003 was chosen), 4 shared
NT verses, 4 labels each (human, omit, char_edit, same-script wrong
language). 128 units. Smoke is four units, one of each label, and is not
merged.

## Estimand

Equal-language mean of the four-kind accuracy mean. Language is the
inferential unit. The 95% interval is language-blocked.

## Promising rule

Pursue a disjoint confirmation only if Jev fitness is at least 0.80, clean
accuracy is at least 0.90, and the language-blocked interval for Jev fitness
lies entirely above L0003's fitness on this slice.

## Outcome

Full run `20260917T182353Z-luna-jev-anomaly-jev`. Smoke
`20260917T182348Z-luna-jev-anomaly-smoke` is excluded.

Jev intact < 0.5 scores **0.77** `[0.70, 0.83]`. Clean accuracy is
**0.22**. That is 0.02 above always-flag (0.75). L0003 is 0.52 on the
same units because it misses omit and wrong language. The primary fails
the promising rule.

The diagnostic wrong-language Noul left all 32 real verses alone and
caught 27/32 same-script swaps. See [`result.md`](result.md).
