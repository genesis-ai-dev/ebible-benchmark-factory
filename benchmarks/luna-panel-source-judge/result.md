# Result: few-shot Luna verifier on the frozen 8-draw pool

Run: `20260828T172309Z-luna-panel-source-judge-2180fc0b`

Luna-as-verifier is not a good selector. It recovered **9%** of the known
oracle@8 ceiling and failed the promising rule.

| Measure | Result |
|---|---:|
| Expected single-draw chrF++ | 34.90 |
| Judge-selected chrF++ | 35.31 |
| Judge − single draw | **+0.41** `[-0.63, +1.54]` |
| Oracle@8 − single draw | +4.44 |
| Ceiling recovered | 0.09 |
| Languages improved | 6 / 8 |
| Oracle matches | 3 / 40 |
| MBR matches | 12 / 40 |
| Longest matches | 3 / 40 |
| Parse failures | 0 / 40 |
| Judge cost | $0.0375 |

Smoke `20260828T172252Z-luna-panel-source-judge-edcbf28e` is not in the estimate.
All 40 full calls were exact `openai/gpt-5.6-luna` via OpenAI.

| Language | Judge − single draw |
|---|---:|
| Kaiwá | +2.05 |
| Vwanji | +1.25 |
| Assyrian Neo-Aramaic | +1.10 |
| Limbu | +0.46 |
| Martu Wangka | +0.09 |
| Tzotzil | +0.06 |
| Gata' | −0.55 |
| Usarufa | −1.14 |

The +1.0 rule fails. The interval crosses zero. Gata' is again negative, and
Usarufa is negative on this larger pool even though the old N=3 Usarufa screen
passed. Candidate labels are spread (1 through 8 all appear). Length bias is
not the failure mode.

**Decision:** do not ship a Luna self-judge over these drafts. The pool stays
frozen at [`benchmark-data/luna-sparse-panel-bon-v1`](../../benchmark-data/luna-sparse-panel-bon-v1).
Try a different selector on the same verses; do not regenerate.
