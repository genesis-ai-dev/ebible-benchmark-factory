# Result: Jev selector on the frozen 8-draw pool

Run: `20260917T180043Z-luna-panel-jev-selector-jev`

Jev is not a reliable Best-of-N picker here. The preregistered noul-argmax
selector is a wash. The listwise Choice diagnostic is a small unresolved
positive, in the same band as the rejected Luna judge, and far below chrF-MBR.

| Selector | Gain vs single draw | 95% CI | Langs + | Promising |
|---|---:|---|---:|---|
| Gold oracle | +4.44 | [+3.64, +5.43] | 8/8 | ceiling |
| chrF-MBR (offline) | +1.21 | [+0.41, +2.15] | 8/8 | numeric pass |
| Jev listwise Choice | +0.52 | [−0.55, +1.60] | 6/8 | no |
| Luna judge | +0.41 | [−0.63, +1.54] | 6/8 | no |
| **Jev noul-argmax (primary)** | **−0.05** | **[−1.18, +1.15]** | **5/8** | **no** |

Smoke `20260917T180036Z-luna-panel-jev-selector-smoke` is not in the estimate.
All 40 full calls were `jev-1.13.0`. No empties. About 240k input tokens,
roughly $0.01. Mean Choice confidence was 0.24. Noul and Choice agreed on
25/40 units. Oracle matches: 5/40 for both.

| Language | Noul-argmax | Choice |
|---|---:|---:|
| Kaiwá | +1.36 | +1.83 |
| Assyrian Neo-Aramaic | +0.73 | +1.59 |
| Limbu | +0.72 | +0.76 |
| Gata' | +0.54 | −0.14 |
| Martu Wangka | +0.14 | +0.14 |
| Vwanji | −0.28 | +0.88 |
| Tzotzil | −1.71 | +1.24 |
| Usarufa | −1.90 | −2.13 |

**Decision:** do not ship Jev as an automatic picker on this pool. The useful
TypeSafe signal is the low confidence, not the winner: when Jev is this unsure,
show a few drafts to the translator. Keep the pool frozen. chrF-MBR remains
the best gold-blind automatic rule we have measured here.
