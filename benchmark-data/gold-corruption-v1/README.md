# Gold corruptions v1

A data slice, not a leaderboard. Each row is one English verse, its human
gold, and a single labeled corruption of that gold. There are no model calls.

The 80 evaluation verses are shared across 18 NT-complete panel languages.
Donor verses used for retrieval, grafts, and IBM Model 1 never include those
80 verses. The frozen extract has **6,220** rows. `omit` and `char_edit`
always fired; `name_number` is the sparse class (487) because many verses
have no digit or aligned name to swap.

## What a row is

| Field | Meaning |
|---|---|
| `source` | English ULB |
| `gold` | human eBible target |
| `gold_corrupted` | the same gold after one operator |
| `error_kind` | `wrong_verse`, `omit`, `neighbor_graft`, `name_number`, or `char_edit` |
| `alignment_ok` | true when Model 1 chose the swapped target token |
| `donor_verse_id` | neighbor verse, when the operator used one |
| `replaced` / `inserted` | the local edit, when there is one |

## Error kinds

- **wrong_verse** — neighbor gold attached to this English
- **omit** — drop one mid-IDF target word
- **neighbor_graft** — swap a target word for one from a similar gold verse
- **name_number** — swap a digit string or an aligned name
- **char_edit** — one insert, delete, or substitute inside a target word, using letters already in that gold

The v2 joint detector is [`saved/l0003.py`](saved/l0003.py). It leaves
about 90% of real verses alone, catches every wrong-verse copy, and
catches about half of the other wrecks. On 19 unused languages it
scores 0.700. The write-up is [`research.md`](research.md). Missing
words, pasted neighbors, and name/number swaps are the leftover work.

## Fitness

`should_flag` is false on the human verse and true on every broken copy.
Published 0.74-range numbers on this extract used the old half-and-half
average (real verses vs mean of wreck types), where always-flag and
never-flag are both 0.5. The current factory grade is the mean of
real-verse accuracy and each wreck type.

```bash
ebiblebench corruptions-score path/to/champion.py
ebiblebench corruptions-generate benchmark-data/gold-corruption-v1
ebiblebench corruptions-generate benchmark-data/gold-corruption-v1 --force
```

## Layout

```text
plan.yaml
data/
  languages.json
  verses.json
  summary.json
  corruptions/*.jsonl
```
