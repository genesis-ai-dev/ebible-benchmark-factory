# Research contract: larger PEV confirmation

The fresh ten-verse screen found +2.72 chrF++ and 7/10 wins from an explicit
same-verse PEV English paraphrase. Luna did not copy PEV's explanatory
additions, but the interval included zero, mean TER worsened by 0.22, and one
output contained a stray Bengali character. This benchmark is the
preregistered larger confirmation, not a continuation of outcome-guided
screening.

Thirty entirely new Gata' verses are selected from Gospels, Acts, Pauline
letters, and General Epistles. They exclude the 600 approved examples, 419
unique prior or historical evaluation indices, and normalized source
duplicates. Selection uses source metadata and PEV row availability but never
reads PEV content or held-out Gata' text. PEV has no usable Revelation rows, so
that stratum remains outside scope.

Each unit receives contemporaneous exact-Luna calls with reasoning disabled.
Both arms use the identical 20 approved gold Gata' examples. `gold_20` is the
ordinary prompt. `pev_paraphrase` adds the aligned PEV string using byte-identical
wording from the screen: ULB remains authoritative and PEV explanation absent
from ULB must not be added.

Confirm for Gata' only if PEV gains at least +1.0 mean chrF++, the 95% paired
unit-bootstrap interval excludes zero, at least 18/30 units improve, mean TER
does not worsen, foreign-script units do not increase, and manual review finds
no major semantic regression or explanatory additions. All criteria are
conjunctive. A Gata' pass still requires fresh second-language replication
before any general low-resource recommendation. Sixty calls are expected to
cost $0.21, with a $0.34 stop-and-review ceiling.

## Result

All 60 calls succeeded for $0.228774. PEV changed mean chrF++ by -0.19
`[-1.89, +1.45]`, improved 17/30 units, and worsened TER by 1.20. Both arms had
zero foreign-script units, but manual review found an explicit “a lot” addition
on John 19:1 cued by PEV. The unconditional mechanism is rejected.

A transparent post-hoc diagnostic found one coherent applicability hypothesis:
PEV content-word expansions from 2× to under 3× gained +5.79 on 5 screen units
and +2.57 on 9 units in this run, with 12/14 wins overall. Because this gate is
outcome-discovered, it requires an entirely fresh preregistered confirmation
and cannot rescue the failed result reported here.
