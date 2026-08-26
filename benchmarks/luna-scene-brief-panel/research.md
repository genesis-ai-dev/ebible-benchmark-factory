# Research contract: sparse-panel scene-brief confirmation

The Gata' screen rejected construe-then-perform against span few-shot
(-3.28 chrF, interval entirely negative). That cannot decide the production
question for low-resource drafting in general. This confirmation repeats the
same isolated contrast on the frozen sparse eight-language panel, with five
fresh shared three-verse spans that do not overlap the Gata' screen.

## Decision

Decide whether Autopilot should construe a scene and draft from that brief, or
whether one few-shot call over the same span is enough.

## Arms

Exact `openai/gpt-5.6-luna`, reasoning disabled. Ten approved examples retrieved
once per language-span from the concatenated English sources.

1. `span_fewshot`: one call drafts the three verses as JSON.
2. `scene_brief`: one English construe over exactly those three sources, then
   one perform call from the deterministic brief. No window growth, no
   verifiers, no cell-by-cell arm.

Primary estimand: equal-language mean paired chrF++ (scene minus span). Each
language mean is the 15 verse pairs. Bootstrap resamples languages. Promising
only if the mean is at least +1.0, the 95% interval is entirely positive, at
least 6 of 8 languages improve, and mean TER does not worsen.

Frozen spans: JHN 12:47-49, ACT 13:43-45, 1TH 5:9-11, 1JN 3:4-6, REV 22:14-16.

## Outcome

Full run `20260826T044353Z-luna-scene-brief-panel-78744a9c` (2026-08-26, eight
sparse languages, exact `openai/gpt-5.6-luna`). Smoke
`20260826T044309Z-luna-scene-brief-panel-b11e0833` is not in the estimate.

Equal-language scene minus span is **-1.12** `[-2.56, -0.05]`. 2/8 languages
positive. TER +2.52 worse. Cost $0.0838. The promising rule fails on every
clause. Gata' on these new spans is −1.23, same direction as the development
screen. A complete-output sensitivity after four empty cells is −0.83 with the
same two language wins.

**Decision:** construe-then-perform is not a good idea for production drafting
on this panel. Do not add verifiers or window growth as a rescue on these
units. See [`result.md`](result.md).
