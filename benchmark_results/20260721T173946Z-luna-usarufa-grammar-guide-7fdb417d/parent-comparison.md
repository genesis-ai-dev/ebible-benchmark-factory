# Parent comparison: conservative corpus-induced grammar guide

The reusable guide improved mean sentence chrF++ from 27.96 in the exact stored
parent baseline to 29.74, a mean change of **+1.78** across ten fresh Usarufa
verses. Eight verses improved and two worsened. A paired bootstrap conditional
on these stored generations gives `[+0.23, +3.36]`.

| Verse | chrF change |
|---|---:|
| MRK 14:61 | +3.36 |
| LUK 24:11 | +1.90 |
| ACT 5:26 | +1.12 |
| ACT 25:22 | +0.77 |
| 2TH 3:17 | +5.40 |
| 2TH 3:2 | +1.49 |
| HEB 11:27 | +6.14 |
| JAS 1:27 | −0.14 |
| REV 3:15 | +0.78 |
| REV 11:16 | −3.00 |

The guide added 487 prompt tokens on average. All calls used exact
`openai/gpt-5.6-luna` through Azure, with zero reasoning tokens and no failures;
the ten guide calls cost $0.022972.

This is the first promising non-example-only mechanism in the Usarufa research
line, but not a confirmed win. The +1.78 estimate is just below the +2 practical
threshold, and the comparator was stored because the OpenRouter weekly cap
prevented a contemporaneous baseline rerun. The interval above conditions on
the stored generations and does not account for the large cross-run generation
variance previously observed. Repeat the exact two-arm design after budget
reset before making a production claim.
