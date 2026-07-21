# Source-only semantic-scaffold result

Run: `20260721T182549Z-luna-usarufa-semantic-scaffold-confirmation-bcdefe16`

| Measure | Baseline | Semantic scaffold | Paired change |
|---|---:|---:|---:|
| Mean sentence chrF++ | 28.21 | 26.94 | −1.27 |
| Mean sentence BLEU | 3.61 | 3.43 | −0.18 |
| Mean sentence TER (lower is better) | 100.62 | 102.21 | +1.59 |
| Mean capped word edits (lower is better) | 31.80 | 32.40 | +0.60 |
| Mean prompt tokens | 2,581.4 | 2,645.7 | +64.3 |
| Reported cost | $0.021366 | $0.027878 | +$0.006513 |

Primary paired chrF++ interval: `[-3.26, +0.74]`; 2 of 10 verses improved.
The result fails the frozen advance rule.

## Verse-level chrF++ changes

| Verse | Change |
|---|---:|
| Mark 14:61 | −0.52 |
| Luke 24:11 | −2.41 |
| Acts 5:26 | +5.23 |
| Acts 25:22 | −2.76 |
| 2 Thessalonians 3:2 | −8.16 |
| 2 Thessalonians 3:17 | −1.39 |
| Hebrews 11:27 | −2.28 |
| James 1:27 | −0.78 |
| Revelation 3:15 | +0.76 |
| Revelation 11:16 | −0.39 |

## Interpretation

This was the clean attribution test missing from the earlier combined-aid
benchmark. Source-only clarification is not a hidden positive component on
these items. It can change the model's target-language lexical choices and
clause realization even when its English paraphrase is source-faithful.
