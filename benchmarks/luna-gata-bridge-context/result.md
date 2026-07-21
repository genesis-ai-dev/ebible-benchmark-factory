# Luna Gata' bridge-context result

Run: `20260721T195456Z-luna-gata-bridge-context-c885fad5`

| Measure | Gold 20 | Odia bridge | Hindi bridge |
|---|---:|---:|---:|
| Mean sentence chrF++ | 34.03 | 30.77 | 33.70 |
| Mean sentence TER (lower is better) | 88.25 | 91.53 | 87.36 |
| Mean prompt tokens | 3,785.8 | 3,947.7 | 3,868.3 |
| Reported cost | $0.043106 | $0.031987 | $0.038784 |

The Odia bridge changed mean chrF++ by **-3.26**, with a paired unit-bootstrap
interval of `[-6.34, -0.49]`, and improved only 2 of 10 verses. Mean TER
worsened by 3.28. The Hindi bridge changed chrF++ by **-0.33**
`[-1.75, +1.09]`, improved 4 of 10, and improved mean TER by an unresolved
0.90. Neither arm passes any substantive part of the frozen promising rule.
All 30 exact-Luna calls succeeded for $0.113876.

## Manual and contamination check

There is no evidence of wholesale Odia copying: the Odia-arm outputs averaged
only 12.65 chrF++ against the Odia bridge itself. There is nevertheless a small
directional anchoring signal. Relative to the ordinary output for the same
verse, the Odia-arm output moved +1.48 chrF++ closer to the bridge on average.
The clearest case is Philippians 3:16 (+6.07 toward Odia), where the ordinary
output says to hold firmly while the bridge-conditioned output changes to the
Odia/Hindi-style instruction to walk according to what has been reached. That
change costs 9.03 chrF++ against the held-out Gata' reference.

The aligned bridge files also expose a production hazard that line-count checks
cannot detect. The Odia line for Luke 20:23 contains the following clause,
“show me a coin,” although the English and Gata' lines stop before it. Luna did
not copy that extra clause, but the mismatch proves that nominal verse identity
does not guarantee exact semantic boundaries across editions. This makes a
same-verse bridge less dependable than it appears even before model behavior is
considered.

Hindi avoids the same-script confound and largely leaves outputs unchanged. It
helps Acts 11:21 by +4.24 and Acts 17:19 by +1.17 chrF++, but hurts Hebrews
10:10 by -4.55 and Revelation 22:12 by -3.39. Manual comparison finds ordinary
fluent-looking Gata' variation rather than a consistent correction mechanism.

**Decision:** reject raw same-verse bridge context. Same-script Odia context is
actively harmful on this screen; different-script Hindi context is neutral and
adds tokens. A safer remaining source-only direction is neighboring English
passage context: it can clarify discourse without injecting another language,
unverified target forms, or cross-edition target-side boundaries.
