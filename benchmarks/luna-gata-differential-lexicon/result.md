# Luna Gata' repeated differential-lexicon result

Run: `20260721T194051Z-luna-gata-differential-lexicon-35685941`

| Measure | Result |
|---|---:|
| Gold-20 mean chrF++ | 35.79 |
| Differential-lexicon mean chrF++ | 34.93 |
| Lexicon minus baseline | -0.86 |
| 95% unit-bootstrap interval | [-4.82, +3.05] |
| Positive units | 5 / 10 |
| TER improvement | +1.66 `[-4.07, +7.47]` |
| Mean prompt tokens, baseline / lexicon | 3,822 / 3,935 |
| Total run cost | $0.082559 |

All 20 exact GPT-5.6 Luna calls succeeded with reasoning disabled. Three needed
tag-format repair only. The method failed the frozen chrF++, win-count, and
manual-safety rules despite a small unresolved TER advantage.

The fresh split confirms that the problem is not only noisy single-pair
alignment. On `MRK 5:2`, the induced string was a valid generic target stem for
`spirit`, yet adding the statistical clue changed Luna's correct baseline
`unclean spirit` into `Holy Spirit`. The target hint became a semantic anchor
stronger than the English modifier. Other units improved substantially, such as
the Peter name in `JHN 18:26`, but only half improved overall.

This closes explicit automatically induced target hints for now: stricter
alignment can improve lexical correctness without making prompt exposure safe.
A different remaining direction is source-grounded quality-aware decoding,
where ordinary prompts generate alternatives and a separate reference-free MT
quality estimator selects among them without injecting target hints.
