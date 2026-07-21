# Luna Gata' cycle-selection diagnostic result

Run: `20260721T194919Z-luna-gata-cycle-selection-diagnostic-287b2526`

| Measure | Result |
|---|---:|
| Cycle-selected mean forward chrF++ | 34.62 |
| Expected random-member mean | 35.36 |
| Selection gain | -0.74 |
| 95% unit-bootstrap interval | [-2.78, +1.02] |
| Higher-forward-chrF selections | 6 / 10 |
| Oracle matches | 6 / 10 |
| Mean backtranslation chrF++ | 63.49 |
| Backtranslation cost | $0.062495 |

All 20 exact-Luna backtranslations succeeded with reasoning disabled and no
format repairs. The method failed the frozen effect, selection-count, and
semantic-safety rules.

Most importantly, cycle consistency did not reject the known `MRK 5:2`
Holy-Spirit regression. Luna backtranslated the bad candidate containing the
Gata' wording for Holy Spirit as “a man possessed by an evil spirit,” making it
look more source-faithful than the correct unclean-spirit candidate. The model
was reconstructing a familiar Bible verse or normalizing its meaning rather
than exposing the candidate's literal error. High English reconstruction score
therefore cannot safely stand in for forward adequacy here.

This closes Luna self-backtranslation as a selector. A materially different
remaining prompt direction is a high-resource bridge translation of the same
verse: it supplies an independent semantic reference before generation rather
than trying to detect errors after generation or injecting guessed Gata' forms.
