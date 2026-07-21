# Source-grounded judge screen result

Run: `20260721T184234Z-luna-usarufa-source-judge-screen-bf9389dc`

| Measure | Result |
|---|---:|
| Expected single-draw mean chrF++ | 25.59 |
| Judge-selected mean chrF++ | 26.63 |
| Judge minus expected single draw | +1.04 |
| 95% unit-bootstrap interval | [+0.14, +1.77] |
| Positive units | 11 / 12 |
| Judge oracle matches | 6 / 12 |
| Judge longest matches | 5 / 12 |
| Judge MBR matches | 4 / 12 |
| Judge calls | 12 / 12 successful |
| Judge cost | $0.034710 |
| Candidate-generation cost | $0.082153 |
| Combined workflow cost | $0.116863 |

The judge selected candidate one ten times and candidate three twice; balanced
A/B/C labels rule out a simple label-position explanation. The two deviations
from candidate one were both useful by chrF: Acts 9:7 (+6.22) and Romans 14:13
(+4.28). It explicitly rejected the repetitive MBR selections for Revelation
19:4 and Galatians 3:11.

This satisfies the frozen exploratory rule but is not a confirmation. The
candidate outputs and gold outcomes existed before the method was designed.
The method must next operate end-to-end on unseen candidates from a different
low-resource language.
