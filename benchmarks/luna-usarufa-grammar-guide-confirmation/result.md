# Paired confirmation result

Run: `20260721T182116Z-luna-usarufa-grammar-guide-confirmation-52d1c424`

| Measure | Baseline | Grammar guide | Paired change |
|---|---:|---:|---:|
| Mean sentence chrF++ | 27.04 | 27.46 | +0.41 |
| Mean sentence BLEU | 3.43 | 3.74 | +0.31 |
| Mean sentence TER (lower is better) | 102.76 | 93.43 | −9.33 |
| Mean capped word edits (lower is better) | 31.40 | 31.50 | +0.10 |
| Mean prompt tokens | 2,581.4 | 3,068.4 | +487.0 |
| Reported cost | $0.028567 | $0.030628 | +$0.002061 |

Primary paired chrF++ interval: `[-1.87, +3.03]`; 5 of 10 verses improved.
The result fails the frozen replication rule.

## Verse-level chrF++ changes

| Verse | Change |
|---|---:|
| Mark 14:61 | +0.73 |
| Luke 24:11 | −4.51 |
| Acts 5:26 | +1.23 |
| Acts 25:22 | −1.63 |
| 2 Thessalonians 3:2 | −1.12 |
| 2 Thessalonians 3:17 | −4.01 |
| Hebrews 11:27 | +9.30 |
| James 1:27 | −2.56 |
| Revelation 3:15 | +4.11 |
| Revelation 11:16 | +2.59 |

## Qualitative caution

The +9.30 score on Hebrews 11:27 is not a safe semantic win: the output does
not preserve the gold reference's attested expression for Egypt. This is a
concrete example of surface-overlap metrics being insufficient for semantic
claims in Usarufa. The research conclusion is consequently stricter than the
small positive mean alone would suggest.
