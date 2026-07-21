# Luna Gata' masked-contrast result

Run: `20260721T191503Z-luna-gata-masked-contrast-ed73dcda`

| Measure | Result |
|---|---:|
| Gold 20 mean chrF++ | 39.09 |
| Gold 26 mean chrF++ | 38.77 |
| Masked contrast mean chrF++ | 38.60 |
| Masked contrast minus gold 26 | -0.17 |
| 95% unit-bootstrap interval | [-1.73, +1.38] |
| Positive units versus gold 26 | 4 / 10 |
| TER improvement versus gold 26 | +0.83 `[-1.10, +2.91]` |
| Mean prompt tokens, gold 20 / gold 26 / contrast | 3,844 / 4,955 / 5,246 |
| Total run cost | $0.171876 |

All 30 exact GPT-5.6 Luna calls succeeded with reasoning disabled. Seven
responses needed only the benchmark's tag-format repair; no translation was
discarded.

The source-only WITH/WITHOUT contrasts did not improve translation. Their mean
chrF++ was slightly below both controls, only four units improved over the
equal-row-count control, and the method used 291 more mean prompt tokens than
26 ordinary examples. The small TER advantage is unresolved and does not
offset failure of the frozen chrF++, win-count, and manual-safety rules.

Manual inspection agreed with the aggregate result. Some contrast outputs made
plausible local improvements, especially terminology in `REV 14:1`, but the
same arm changed obedience toward faith in `ROM 15:18` and rendered 144,000 as
an incorrect much larger number in `REV 14:3`. Complete contrast rows therefore
add too much inferential burden and noise. A narrower post-hoc development
direction is to distill candidate terms, accept only forms literally attested
in the approved WITH translations, and pass only that compact glossary to the
translator.
