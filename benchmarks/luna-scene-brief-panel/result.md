# Result: sparse-panel scene-brief confirmation

Run: `20260826T044353Z-luna-scene-brief-panel-78744a9c`

Construe-then-perform is not a good production idea. On eight sparse
languages and five fresh shared spans, the scene brief lost to a single
few-shot call over the same span.

| Measure | Span few-shot | Scene brief | Scene − span |
|---|---:|---:|---:|
| Equal-language chrF++ | 33.90 | 32.78 | **-1.12** |
| Mean TER (lower is better) | 89.92 | 92.44 | +2.52 worse |
| Reported cost | $0.0338 | $0.0500 | — |

The language-clustered interval is `[-2.56, -0.05]`. It is entirely negative.
Only 2 of 8 languages improve (Martu Wangka +0.22, Usarufa +0.80). Gata'
replicates the earlier screen at −1.23. All 120 calls used exact
`openai/gpt-5.6-luna`. Total $0.0838. Smoke
`20260826T044309Z-luna-scene-brief-panel-b11e0833` is separate.

Intent-to-treat keeps four empty cells: one Tzotzil span-parse miss and one
unparseable Kaiwá construal (three verses). A complete-output sensitivity is
still −0.83 with the same two language wins. That is a diagnostic, not a new
primary.

## Language effects

| Language | Span | Scene | Δ |
|---|---:|---:|---:|
| Assyrian Neo-Aramaic | 51.1 | 49.0 | −2.03 |
| Gata' | 34.8 | 33.5 | −1.23 |
| Kaiwá | 27.4 | 21.9 | −5.49 |
| Limbu | 39.5 | 39.3 | −0.19 |
| Martu Wangka | 27.8 | 28.0 | +0.22 |
| Tzotzil | 29.5 | 29.2 | −0.39 |
| Usarufa | 25.5 | 26.3 | +0.80 |
| Vwanji | 35.6 | 35.0 | −0.68 |

**Decision:** do not ship Autopilot's construe-then-perform step. It fails the
+1.0 rule, the all-positive interval, the 6/8-language rule, and TER. The two
positive languages are small and do not justify a further confirmation on this
mechanism. Window growth and verifiers were not tested; they would need their
own contrast against this span few-shot baseline, not against verse-by-verse
prompting.
