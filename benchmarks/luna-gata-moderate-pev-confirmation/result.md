# Moderate-expansion Gata' PEV confirmation result

Run: `20260721T202211Z-luna-gata-moderate-pev-confirmation-f7ef5d8c`

| Measure | Gold 20 | Gated PEV | Paired change |
|---|---:|---:|---:|
| Mean sentence chrF++ | 33.16 | 32.31 | -0.86 |
| 95% paired chrF++ interval | — | — | [-2.58, +0.70] |
| Positive units | — | — | 11 / 24 |
| Mean sentence TER (lower is better) | 90.35 | 91.62 | +1.27 |
| Mean prompt tokens | 3,894.0 | 3,998.3 | +104.3 |
| Foreign-script units | 0 | 0 | 0 |
| Reported cost | $0.100965 | $0.101636 | +$0.000671 |

All 48 exact-Luna calls succeeded for $0.202601. Four baseline and seven PEV
outputs required wrapper removal. The outcome-discovered gate fails every
numeric confirmation condition: the effect is below +1.0, its interval includes
zero, only 11/24 units improve rather than 15, and TER worsens.

Manual inspection does not reveal a metric-only rescue. Acts 5:41 loses 11.30
chrF++ and its PEV-conditioned wording no longer clearly preserves being
*counted worthy* to suffer dishonor. Luke 9:52 loses 8.13 chrF++ even though TER
improves, illustrating continued metric disagreement rather than a stable PEV
benefit. Some verses improve cleanly, including Luke 1:49 (+4.33), Mark 11:29
(+4.12), and 1 Peter 2:25 (+3.58), but they are outnumbered and do not form the
predeclared policy effect. Both arms remain script-pure.

**Decision:** reject the `2 <= ratio < 3` PEV gate and end the PEV threshold
line. The original 14-unit subgroup was a post-hoc false positive. No further
length band should be mined from these outcomes.
