# Fable Gata' source-judge result

Clean run: `20260721T185916Z-fable-gata-source-judge-screen-5328bfcc`

| Measure | Fable result |
|---|---:|
| Expected single-draw mean chrF++ | 33.44 |
| Fable-selected mean chrF++ | 33.72 |
| Fable minus expected single draw | +0.27 |
| 95% unit-bootstrap interval | [−0.51, +1.08] |
| Positive units | 5 / 10 |
| Fable minus candidate one | −0.55 `[−1.50, +0.24]` |
| Oracle / MBR / longest matches | 2 / 1 / 3 of 10 |
| Candidate selections (1 / 2 / 3) | 4 / 1 / 5 |
| Fable judge cost | $0.769050 |
| Clean workflow cost with frozen candidates | $0.873437 |

Fable's mean was +0.98 above Luna's selected mean, but that contrast was driven
by two Revelation verses; Fable was better on three units, worse on two, and
made the same selection on five. It cost 16.3 times as much as the Luna judge.

The stronger judge therefore does not solve candidate selection. The effect
against a random candidate is small and unresolved, only half the units
improve, and simply taking candidate one remains better on this sample.

Two earlier attempts are excluded in full because Fable sometimes consumed
the inherited output ceiling before emitting a label: the 32-token run cost
$1.74054 and had four empty responses; the 256-token run cost $0.76075 and had
one. Neither contributed any row to the clean result.
