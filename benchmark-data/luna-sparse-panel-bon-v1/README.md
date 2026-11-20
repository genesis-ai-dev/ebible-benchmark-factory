# Sparse-panel Luna 8-draw pool v1

Frozen candidate pool for selector iteration. Do **not** regenerate these
drafts. Add a new selector that reads this extract and scores against gold
offline.

Source run: `20260820T052720Z-luna-oracle-best-of-n-f7af0011`.
Eight independent exact-prompt Luna draws, 20 approved examples each, eight
sparse languages, five shared verses. Gold chrF++ of the best draft is +4.44
over the expected single draw. Gold is for scoring only. Selectors may not
read `reference_text`.

## Layout

```text
data/trials.jsonl   # byte-identical parent run; full prompts and completions
data/units.jsonl    # one row per language-verse with the eight drafts
score_selection.py  # language-weighted gain for a gold-blind choice file
```

`units.jsonl` includes the approved-example prompt block so a later judge can
reuse the same few-shot evidence without opening `trials.jsonl`.

## Score a selector

Write JSONL with `unit_id` and `selected_candidate` (1–8):

```bash
PYTHONPATH=src python3 benchmark-data/luna-sparse-panel-bon-v1/score_selection.py \
  choices.jsonl
```

Failed or missing choices score as empty under intent-to-treat.

## First selector

[`../../benchmarks/luna-panel-source-judge`](../../benchmarks/luna-panel-source-judge)
is the few-shot Luna verifier on this pool. It recovered +0.41 chrF of the
+4.44 ceiling and is rejected. Next selectors should reuse this extract.
