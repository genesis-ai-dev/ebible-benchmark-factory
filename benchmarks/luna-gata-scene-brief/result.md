# Result: Gata' scene-brief span drafting

Run: `20260826T043801Z-luna-gata-scene-brief-33eb3622`

Scene-brief drafting lost to span few-shot. The Autopilot construe-then-perform
step is not promising on this screen.

| Measure | Cell few-shot | Span few-shot | Scene brief | Scene − span |
|---|---:|---:|---:|---:|
| Mean sentence chrF++ | 32.25 | 33.59 | 30.31 | **-3.28** |
| Mean sentence TER (lower is better) | 88.49 | 86.94 | 90.21 | +3.28 worse |
| Reported cost | $0.0147 | $0.0078 | $0.0111 | — |

The paired verse interval is `[-5.19, -1.41]`. The span-clustered interval is
`[-6.33, -0.76]`. Both sit entirely below zero. Only 5 of 24 verses and 2 of 8
spans favor the scene brief. All 48 exact-Luna calls succeeded (24 cell, 8
span, 8 construe, 8 perform) for $0.0336, with no empties, repairs, or provider
drift (`openai/gpt-5.6-luna` / Azure). Smoke
`20260826T043738Z-luna-gata-scene-brief-c6b61dde` is separate.

Span few-shot minus cell few-shot is +1.34 `[-0.30, +2.97]`. That interval
crosses zero, so seeing the whole span is unresolved, not a confirmed win.

## Span effects (scene − span)

| Span | Verses | Δ chrF |
|---|---|---:|
| s00 | JHN 8:48–50 | -6.29 |
| s01 | LUK 22:69–71 | -3.89 |
| s02 | ACT 15:31–33 | -0.12 |
| s03 | EPH 4:6–8 | -1.39 |
| s04 | EPH 4:2–4 | +0.96 |
| s05 | HEB 11:17–19 | -3.08 |
| s06 | HEB 6:14–16 | -12.43 |
| s07 | REV 9:13–15 | +0.03 |

## Manual review

Construe always parsed. Five spans closed; three stayed open. The briefs are
coherent English scene notes. They also name speakers, narrators, and
theological frames the three verses do not force (Abraham and a “scriptural
narrator” on Hebrews 6; “one body / one Spirit” on Ephesians 4:2–4). That is
the failure mode this design exists to prevent.

The largest loss, Hebrews 6, is completeness and wording drift, not a missed
tag. Span few-shot stays closer to attested Gata' promise/oath phrasing. The
scene draft shortens 6:15 and leans on the English summary. The two tiny
positive spans (+0.96, +0.03) do not show a repair of over-clarification.

**Decision:** reject construe-then-perform as a production default. It misses
the +1.0 threshold, the all-positive interval, the 6/8-span rule, and TER.
Do not add verifiers or window growth on this panel. A later study may still
ask whether one span call beats verse-by-verse; that comparison is unresolved
here.
