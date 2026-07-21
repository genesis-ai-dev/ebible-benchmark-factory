# Research contract: moderate-expansion PEV gate

PEV failed a 30-unit unconditional confirmation. A post-hoc diagnostic across
the original screen and confirmation found a coherent applicability pattern:
when PEV contained at least 2.0 but less than 3.0 times as many frozen English
content tokens as ULB, PEV gained +5.79 on 5 screen units and +2.57 on 9
confirmation units, with 12/14 wins. PEV expansions of 3× or more averaged
-1.16. Because the threshold was discovered after outcomes, none of this is
confirmatory evidence.

This benchmark is the one authorized fresh test of that exact gate. Twenty-four
entirely new Gata' verses are sampled six each from Gospels, Acts, Pauline
letters, and General Epistles after applying `2 <= PEV/ULB content-word ratio <
3`. The tokenizer, stopwords, bounds, seed, and eligible rows are frozen. The
sample excludes the 600 approved examples, all 449 prior or historical
evaluation indices, and normalized source duplicates. Selection reads English
ULB and PEV text solely to apply the gate; it never reads held-out Gata'.

Each unit receives contemporaneous exact-Luna calls with reasoning disabled.
Both arms use identical 20 approved gold Gata' examples. The PEV prompt wording
is byte-identical to both earlier experiments, keeps ULB authoritative, and
prohibits explanatory additions.

Confirm for eligible Gata' verses only if PEV gains at least +1.0 mean chrF++,
the 95% paired unit-bootstrap interval excludes zero, at least 15/24 units
improve, mean TER does not worsen, foreign-script units do not increase, and
manual review finds no major semantic regression or explanatory addition. All
criteria are conjunctive. A pass still requires second-language replication.
A failure ends the PEV threshold line; no new post-hoc ratio will be tested.
Forty-eight calls are expected to cost $0.19, with a $0.30 ceiling.

## Result

All 48 calls succeeded for $0.202601. Gated PEV changed chrF++ by -0.86
`[-2.58, +0.70]`, improved 11/24 units, and worsened TER by 1.27. Both arms had
zero foreign-script units, and manual inspection did not reveal a credible
quality gain hidden by the metrics. The gate is rejected and, as preregistered,
the PEV threshold line ends here.
