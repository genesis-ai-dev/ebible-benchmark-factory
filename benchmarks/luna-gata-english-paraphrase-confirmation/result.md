# Larger Luna Gata' PEV confirmation result

Run: `20260721T201538Z-luna-gata-english-paraphrase-confirmation-0d59ad43`

| Measure | Gold 20 | PEV paraphrase | Paired change |
|---|---:|---:|---:|
| Mean sentence chrF++ | 34.11 | 33.92 | -0.19 |
| 95% paired chrF++ interval | — | — | [-1.89, +1.45] |
| Positive units | — | — | 17 / 30 |
| Mean sentence TER (lower is better) | 85.66 | 86.86 | +1.20 |
| Mean prompt tokens | 3,773.4 | 3,882.0 | +108.6 |
| Foreign-script units | 0 | 0 | 0 |
| Reported cost | $0.110313 | $0.118460 | +$0.008147 |

All 60 exact-Luna calls succeeded for $0.228774. Three baseline and seven PEV
outputs required removal of wrapper text. PEV fails every numeric confirmation
criterion: the mean is below +1.0, the interval includes zero, only 17/30 units
improve rather than 18, and TER worsens. The screen's +2.72 result therefore
does not replicate as an unconditional policy.

## Manual review

Neither arm contains foreign-script letters, and PEV changes output length by
only +0.1 whitespace-delimited words on average. Long PEV material generally
does not spill into the translation: the very expansive Acts 2:25 paraphrase
contains later clauses, but Luna still outputs only the final source verse.

There is nevertheless at least one concrete addition. For John 19:1, ULB says
Pilate “whipped him,” while PEV says the soldiers hit him “a lot”; the PEV arm
adds an explicit “a lot” expression. That output gains +3.57 chrF++ but worsens
TER by 12.5. Other large losses show semantic anchoring rather than mere random
punctuation: the overlong Acts 2:25 paraphrase changes Lord to God and loses
8.91 chrF++, and James 3:11's fresh-versus-salt interpretation moves away from
the held-out sweet-versus-bitter wording and loses 7.21.

**Decision:** reject PEV as an always-on aid. It fails the preregistered
confirmation statistically and manually.

## Outcome-discovered applicability hypothesis

A post-hoc source-only diagnostic suggests why the ten-verse screen looked
good. Using a fixed English content-word tokenizer, PEV rows whose content-word
length is at least 2.0 but less than 3.0 times the ULB length gained +5.79
chrF++ with 4/5 wins in the screen and +2.57 with 8/9 wins in this separate
confirmation. Rows expanded at least 3× averaged -1.16 across both runs.

This `2 <= ratio < 3` gate was discovered after outcomes and is not evidence
for deployment. Its agreement across the two batches, 12/14 wins overall, is
strong enough for one fresh preregistered gated confirmation. Any failure ends
the PEV line; no further threshold search is warranted.
