# Luna Gata' source-window result

Run: `20260721T200133Z-luna-gata-source-window-8faad4b7`

| Measure | Gold 20 | English ±3 window | Paired change |
|---|---:|---:|---:|
| Mean sentence chrF++ | 30.78 | 30.65 | -0.13 |
| Mean sentence TER (lower is better) | 88.11 | 87.18 | -0.93 |
| Mean prompt tokens | 3,696.4 | 3,959.5 | +263.1 |
| Reported cost | $0.048756 | $0.044076 | -$0.004680 |

The paired chrF++ interval is `[-2.43, +2.64]`; only 4 of 12 verses
improved. The mean TER improvement is 0.93 with an interval of
`[-5.02, +8.42]`. All 24 exact-Luna calls succeeded for $0.092832, with two
baseline and three treatment outputs repaired to the output-only contract.
No treatment output translated or appended the neighboring verses.

## Heterogeneity and manual review

The fixed window has large but inconsistent verse-level effects. Luke 6:32
gains +11.04 chrF++, Acts 13:31 gains +5.19, and Revelation 6:12 gains +3.74.
Eight other verses decline and one gains only +0.69. The largest losses are
John 4:22 (-5.38), 2 Peter 3:15 (-4.02), Hebrews 7:9 (-3.28), and Revelation
2:4 (-3.19).

The positive surface scores do not establish a uniform semantic mechanism. In
Acts 13:31 the ordinary output explicitly resolves “He” as Jesus, while the
context output retains a pronoun like the gold reference. Both preserve the
source meaning; much of the measured gain is reference-style matching. In Luke
6:32 the context changes “what credit” from a praise-like rendering to a
gain/benefit-like rendering, which is plausibly better but still differs from
the reference's blessing expression. Revelation 6:12 becomes more complete,
but also uses a sackcloth-like form that may be a source calque. The losses are
ordinary lexical and syntactic drift, not obvious context leakage.

**Decision:** reject an indiscriminate ±3 English source window. It misses the
+1.0 effect and 8/12-win thresholds by wide margins. The few localized gains
support at most a new, outcome-blind test of relevance-gated source context;
they do not justify presenting all neighboring verses by default.
