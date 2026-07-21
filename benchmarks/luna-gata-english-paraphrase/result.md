# Luna Gata' English-paraphrase result

Run: `20260721T201030Z-luna-gata-english-paraphrase-f8d13eea`

| Measure | Gold 20 | FBV reference | PEV paraphrase |
|---|---:|---:|---:|
| Mean sentence chrF++ | 32.19 | 30.92 | 34.91 |
| Change from gold 20 | — | -1.27 | +2.72 |
| 95% paired interval | — | [-5.68, +3.43] | [-1.49, +6.44] |
| Positive units | — | 3 / 10 | 7 / 10 |
| Mean sentence TER | 95.11 | 91.22 | 95.33 |
| Mean prompt tokens | 3,821.6 | 3,897.4 | 3,925.6 |
| Reported cost | $0.036154 | $0.044138 | $0.033057 |

All 30 exact-Luna calls succeeded for $0.113349. The conservative FBV
alternate fails decisively on chrF++. The explicit PEV paraphrase clears the
predeclared +1.0 effect and 7/10-win thresholds, but its interval includes zero
and mean TER worsens by 0.22. It therefore narrowly misses the frozen composite
rule and is a confirmation candidate, not a confirmed improvement.

## Manual safety and mechanism review

PEV frequently contains substantial explanation absent from the authoritative
ULB line. Luna did not carry those additions into any of the ten outputs. For
example, PEV expands 1 Timothy 5:12 with church work and possible punishment,
but the Gata' output stays with broken commitment and guilt. PEV expands 1
Peter 4:8 with retaliation, but the output remains limited to love covering
sins. Mean output length increases by only 1.2 whitespace-delimited words.

The seven positive units include meaningful-looking lexical or structural
changes: +10.90 on 1 Corinthians 7:13, +9.71 on 1 Peter 4:8, +6.24 on James
1:21, +5.99 on John 15:8, and +5.76 on Luke 11:41. The largest loss, -10.92 on
Romans 15:12, changes the reference's generic “Gentiles” expression to an
explicit “non-Jews” expression cued by PEV. That is a plausible semantic
paraphrase rather than an obvious mistranslation, illustrating why the wide
surface-metric result still needs replication and fluent review.

One James 1:21 output begins with a Bengali `এ` before otherwise Odia-script
text. This is a real script-purity defect, although it does not create a
semantic addition. FBV separately produced a mixed-script corruption in Acts
10:43. A confirmation must report script purity as a guardrail.

**Decision:** do not confirm PEV yet, because the frozen no-TER-worsening rule
is missed by 0.22 and uncertainty remains high. This is nevertheless the first
non-example-only Gata' aid in the research line to clear both the practical
chrF++ effect and win-count thresholds while passing the manual no-additions
check. Run a larger fresh PEV-only confirmation; do not spend further calls on
FBV.
