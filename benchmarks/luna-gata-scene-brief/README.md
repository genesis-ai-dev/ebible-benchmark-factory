# Luna Gata' scene-brief screen

Development screen: does Autopilot's construe-then-perform step beat drafting
the same three-verse span in one few-shot call?

The editor's verse-by-verse prompt is a secondary control. Window growth,
verifiers, and redraft are out of scope. A later eight-language confirmation
is [`../luna-scene-brief-panel`](../luna-scene-brief-panel).

## What is held fixed

- Exact `openai/gpt-5.6-luna`, reasoning disabled
- Ten approved Gata' examples, retrieved once per span from the concatenated
  English sources
- Eight frozen three-verse spans (24 verses), disjoint from the approved pool
  and prior evaluation rows
- Construe sees only those three English verses

## Arms

| Arm | Calls | What happens |
|---|---|---|
| `cell_fewshot` | 24 | One verse, standard `<translation>` prompt |
| `span_fewshot` | 8 | One JSON draft of the whole span |
| `scene_brief` | 8 construe + 8 draft | English scene brief, then the same span draft |

Use [`run.py`](run.py). `ebiblebench run` would fire each span prompt three
times and skip construe.

## Reproduce

Do **not** rerun `prepare_data.py` unless you intend to replace the frozen
split. The hashes in `plan.yaml` must match `data/`.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export OPENROUTER_API_KEY=...
export PYTHONPATH=src

uv run python3 benchmarks/luna-gata-scene-brief/audit_design.py
uv run python3 -m ebiblebench validate benchmarks/luna-gata-scene-brief

# Smoke: one span, 6 calls. Keep this run out of the estimate.
uv run python3 benchmarks/luna-gata-scene-brief/run.py --smoke --yes \
  --results-root benchmark_results

# Full: 48 calls. Resume with --resume RUN_DIR if interrupted.
uv run python3 benchmarks/luna-gata-scene-brief/run.py --yes \
  --results-root benchmark_results

uv run python3 benchmarks/luna-gata-scene-brief/analyze.py \
  benchmark_results/<run-id>
```

Read [`research.md`](research.md) before treating a rerun as the same study.
The promising rule is frozen there.

## Result

Rejected. Scene brief minus span few-shot is **-3.28** chrF++
`[-5.19, -1.41]`, 2/8 spans positive, TER worse.

| Artifact | Path |
|---|---|
| Decision | [`result.md`](result.md) |
| Full run | [`../../benchmark_results/20260826T043801Z-luna-gata-scene-brief-33eb3622`](../../benchmark_results/20260826T043801Z-luna-gata-scene-brief-33eb3622) |
| Smoke (not in the estimate) | [`../../benchmark_results/20260826T043738Z-luna-gata-scene-brief-c6b61dde`](../../benchmark_results/20260826T043738Z-luna-gata-scene-brief-c6b61dde) |

Each run directory has `manifest.json`, `trials.jsonl`, `construe.jsonl`, and
`analysis.json`.
