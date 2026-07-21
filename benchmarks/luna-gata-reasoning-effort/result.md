# Luna Gata' reasoning-effort result

Run: `20260721T202822Z-luna-gata-reasoning-effort-7a086368`

| Measure | Reasoning off | Low reasoning | Paired change |
|---|---:|---:|---:|
| Mean sentence chrF++ | 36.05 | 34.55 | -1.50 |
| 95% paired chrF++ interval | — | — | [-3.10, +0.05] |
| Positive units | — | — | 5 / 15 |
| Mean sentence TER (lower is better) | 87.60 | 89.12 | +1.52 |
| Mean prompt tokens | 3,903.4 | 3,903.4 | 0.0 |
| Mean completion tokens | 128.7 | 165.7 | +37.0 |
| Calls reporting reasoning tokens | 0 / 15 | 3 / 15 | +3 |
| Foreign-script units | 0 | 0 | 0 |
| Reported cost | $0.070137 | $0.073467 | +$0.003330 |

All 30 exact `openai/gpt-5.6-luna` calls succeeded through Azure for
$0.143604. The paired prompts and twenty approved examples were byte-identical;
the requested reasoning effort was the only difference. Neither arm needed a
format repair.

Low reasoning fails every preregistered numeric gate. It loses 1.50 chrF++,
improves only 5/15 units, worsens TER by 1.52, and reports nonzero reasoning
tokens on only 3/15 treatment calls instead of the required 12. The paired
interval lies almost entirely below zero.

Sparse activation is not an alternative positive interpretation. The three
units reporting 114, 106, and 311 reasoning tokens changed chrF++ by -2.60,
-1.95, and +0.84 respectively: a -1.24 mean and one win in a small post-hoc
subset. Manual inspection is consistent with ordinary wording variance rather
than better semantic planning. For example, the low-reasoning Acts 18:28
translation changes a public refutation into wording closer to saying the Jews
were wrong, while several name, word-order, and lexical choices move farther
from the reference. The occasional clean gain does not form a stable pattern.

**Decision:** reject low reasoning as a Gata' translation aid in this setup.
It adds 37 reported completion tokens per call and roughly 4.7% to the arm's
cost without improving quality. Do not spend on a larger multilingual
confirmation of this intervention.
