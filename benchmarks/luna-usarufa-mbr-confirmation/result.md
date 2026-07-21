# Fresh chrF-MBR confirmation result

Run: `20260721T183730Z-luna-usarufa-mbr-confirmation-04ac7cf0`

| Measure | Result |
|---|---:|
| Expected single-draw mean chrF++ | 25.59 |
| MBR-selected mean chrF++ | 27.10 |
| MBR minus expected single draw | +1.51 |
| 95% unit-bootstrap interval | [+0.90, +2.21] |
| Positive units | 11 / 12 |
| MBR minus candidate one | +1.35 `[+0.07, +2.77]` |
| Oracle best-of-three mean | 27.67 |
| MBR oracle matches | 4 / 12 |
| Longest minus expected single draw | +1.45 |
| MBR/longest same selection | 9 / 12 |
| Successful calls | 36 / 36 |
| Reported cost | $0.082153 |

## Decision

Reject recall-weighted chrF-MBR as a confirmed quality mechanism. Although it
passes the numeric threshold, the longest-output negative control explains
nearly all of the effect and manual review finds obvious repetition in a major
measured gain. The clearest example is Revelation 19:4: the selected 38-token
candidate repeats `ánibo` six times. Gold chrF++ rewards that extra overlapping
material, but it is not a sound translation-quality signal.

The next selector should use the English source to test adequacy and explicitly
penalize repetition. Candidate generation itself remains promising: the oracle
best-of-three mean is 27.67, leaving 0.57 chrF between the rejected selector and
the best available candidates on this fresh set.
