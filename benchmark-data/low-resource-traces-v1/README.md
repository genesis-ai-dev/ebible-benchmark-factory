# Low-resource translation traces v1

A data slice, not a leaderboard. The long-term set is every aligned eBible
language. This first cut covers three sparse panel languages and also stores
model drafts so later work can study anomaly detection: how a generated cell
differs from gold, and how that difference changes as more of the project is
already translated.

The languages are Assyrian Neo-Aramaic, Susu, and Mbyá Guaraní. They are
FLORES-absent, have no Wikipedia, and are NT-complete. They also differ by
family, macroarea, and script. Source is English ULB.

## What a row is

For each frozen verse:

| Field | Meaning |
|---|---|
| `source` | English ULB |
| `gold` | human eBible target |
| `generations[keep]` | one 10-shot draft after a random `1 - keep` slice of other gold cells is hidden |
| `available_indices` | gold cells still visible to retrieval |
| `redacted_indices` | gold cells hidden at that keep rate |
| `examples` | the 10 retrieved pairs: `index`, `verse_id`, `source`, `gold` |

Every call is 10-shot. What changes is the parallel corpus the retriever may
see: 25%, 50%, 75%, or 100% of the other gold cells remain. The evaluation
verse is never in that memory.

## First slice

- Languages: `aii` (Syriac), `sus` (Arabic), `gun` (Latin)
- Shared English verses: 40 New Testament rows, one stratum-balanced sample
- Keep fractions: `0.25, 0.50, 0.75, 1.00` of the other gold cells
- Retrieval: 10 branching-BM25 examples from the remaining slice. If
  branching stops early, leftover slots are filled from the same allowed
  pool by plain BM25.
- Model: `openai/gpt-5.6-luna`, reasoning off, temperature omitted
- Completion cap: 768 tokens

That is 40 × 3 × 4 = 480 paid 10-shot calls. Gold rows are already frozen.
Drafts are written only after `--yes`.

## Commands

```bash
ebiblebench traces-sample benchmark-data/low-resource-traces-v1
ebiblebench traces-generate benchmark-data/low-resource-traces-v1 --dry-run
ebiblebench traces-generate benchmark-data/low-resource-traces-v1 --yes
ebiblebench traces-enrich benchmark-data/low-resource-traces-v1
```

`traces-sample` refuses to overwrite frozen verses unless `--force` is passed.
`traces-generate` checkpoints each call in `data/traces/jobs.jsonl` and can be
rerun to resume.

## Layout

```text
plan.yaml
data/
  languages.json    # aii, sus, gun editions and hashes
  verses.json       # frozen shared English indices
  gold/*.jsonl      # source + gold, one row per verse
  traces/*.jsonl    # gold plus generations (after paid run)
```
