# Frozen gold-corruption detectors

## v2 — joint detector, 2026-08-19

Four lines continued the joint search. The winner is **L0003
experiment 19**: other-verse lookup, pasted-neighbor containment,
number and name checks, missing copied words, and a local 1- or
2-letter repair against unused 3-letter windows.

Copied here as [`l0003.py`](l0003.py).

| split | score | real verses | wrong_verse | omit | graft | name | char_edit |
|---|---:|---:|---:|---:|---:|---:|---:|
| practice | 0.75037 | 0.899 | 1.000 | 0.499 | 0.391 | 0.468 | 0.651 |
| holdout | 0.76011 | — | — | — | — | — | — |

Run record (not copied):
`Documents/Finch/benchmarks/agentic/runs/gold-corruption-v2/L0003/`

The write-up is in [`../research.md`](../research.md).

### Other v2 lines

| line | practice | holdout | real verses | omit | graft | name | char_edit |
|---|---:|---:|---:|---:|---:|---:|---:|
| L0001 | 0.74448 | 0.75556 | 0.919 | 0.449 | 0.329 | 0.412 | 0.657 |
| L0002 | 0.73769 | 0.74481 | 0.893 | 0.492 | 0.350 | 0.456 | 0.617 |
| L0000 | 0.65515 | 0.63701 | 0.867 | 0.144 | 0.217 | 0.409 | 0.448 |

## v1 — first joint pass, 2026-08-18

Wrong-verse copies were easy enough that they carried the first
composite score. The other wreck types never got a clean gradient.

**L0002#16** — lookup OR typo/repair OR missing Title-Case name form OR
missing exclusive gold form of English number-words.

| split | score | humans | wrong_verse | omit | graft | name | char_edit |
|---|---|---|---|---|---|---|---|
| practice | 0.70450 | 0.851 | 1.000 | 0.492 | 0.349 | 0.447 | 0.503 |
| holdout | 0.70261 | — | — | — | — | — | — |

On disk (Finch run, not copied here):

`Documents/Finch/benchmarks/agentic/runs/gold-corruption-v1/L0002/champion.py`
