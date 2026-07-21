# Usarufa character-LM selection result

Run: `20260721T203937Z-luna-usarufa-charlm-selection-5f9dd2fc`

| Measure | Result |
|---|---:|
| Expected single-draw mean chrF++ | 21.77 |
| Selector-selected mean chrF++ | 21.49 |
| Selector minus expected draw | -0.29 |
| 95% unit-bootstrap interval | [-1.55, +0.87] |
| Positive units | 5 / 12 |
| Mean TER change (lower is better) | +4.11 worse |
| Longest-candidate matches | 5 / 12 |
| Oracle matches | 3 / 12 |
| Selected candidates (1 / 2 / 3) | 4 / 6 / 2 |
| Foreign-script selections | 0 |
| Selected outputs with a token repeated at least four times | 1 |
| Reported cost | $0.079664 |

All 36 byte-identical-prompt calls succeeded through Azure with exact
`openai/gpt-5.6-luna`, reasoning disabled, and no format repairs. Candidate
selection used only the candidate strings and a character 5-gram model trained
on the 600 approved Usarufa translations. It did not see the English source or
held-out target reference.

The fresh result reverses the exploratory +1.28 chrF++ signal and fails every
quality gate except script purity and the longest-candidate cap. The largest
loss is Luke 13:15 (-5.29), where the selected shorter wording does not realize
the source as completely as the alternatives. Revelation 6:13 loses 2.57 and
selects a short candidate that omits much of the fig-tree and storm comparison.
The selected 1 John 3:12 output repeats its brother construction four times.
Luke 11:36 and Acts 10:12 produce measured chrF++ gains, but their selected
outputs worsen TER by 35 and 33 points respectively. This is target-form
conformity without reliable source adequacy, not a hidden quality improvement.

One unit has an unusable gold reference: the Usarufa corpus stores Revelation
13:3 as the literal string `missing?`. The preregistered intent-to-treat result
above keeps it. Excluding it post hoc gives -0.31 chrF++
`[-1.69, +0.94]`, 5/11 wins, TER 4.49 worse, and 4/11 longest matches. The
decision is unchanged.

**Decision:** reject the fixed target-character-LM selector and do not tune
n-gram order or smoothing on these outcomes. Three generation calls cost 3x a
single draft and the selector did not recover that cost in quality.
