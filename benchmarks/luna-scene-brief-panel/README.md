# Sparse-panel scene-brief confirmation

Production decision: on the frozen sparse eight-language panel, should
Autopilot construe a scene and draft from that brief, or is one few-shot call
over the same span enough?

This is the disjoint confirmation of
[`../luna-gata-scene-brief`](../luna-gata-scene-brief). The Gata' verses from
that screen are excluded. There is no cell-fewshot arm.

## What is held fixed

- Exact `openai/gpt-5.6-luna`, reasoning disabled
- Eight sparse languages: aii, lif, gaq, usa, mpj, kgk, tzo, wbi
- Five shared three-verse spans (15 verses × 8 languages)
- Ten approved examples, retrieved once per language-span from the concatenated
  English sources
- Construe sees only those three English verses (no window growth, no
  verifiers)

Frozen spans: JHN 12:47-49, ACT 13:43-45, 1TH 5:9-11, 1JN 3:4-6, REV 22:14-16.

## Arms

| Arm | Calls | What happens |
|---|---|---|
| `span_fewshot` | 40 | One JSON draft of the span, per language |
| `scene_brief` | 40 construe + 40 draft | English scene brief, then the same span draft |

Primary estimand: equal-language mean of scene minus span. Language is the
inferential unit. Use [`run.py`](run.py). `ebiblebench run` would repeat each
span prompt three times and skip construe.

## Reproduce

Do **not** rerun `prepare_data.py` unless you intend to replace the frozen
split. The hashes in `plan.yaml` must match `data/`.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export OPENROUTER_API_KEY=...
export PYTHONPATH=src

uv run python3 benchmarks/luna-scene-brief-panel/audit_design.py
uv run python3 -m ebiblebench validate benchmarks/luna-scene-brief-panel

# Smoke: one language × one span, 3 calls. Keep this run out of the estimate.
uv run python3 benchmarks/luna-scene-brief-panel/run.py --smoke --yes \
  --results-root benchmark_results

# Full: 120 calls. Resume with --resume RUN_DIR if interrupted.
uv run python3 benchmarks/luna-scene-brief-panel/run.py --yes \
  --results-root benchmark_results

uv run python3 benchmarks/luna-scene-brief-panel/analyze.py \
  benchmark_results/<run-id>
```

Read [`research.md`](research.md) before treating a rerun as the same study.
The promising rule is frozen there: +1.0 chrF, language-clustered CI entirely
positive, at least 6/8 languages improved, TER not worse.

## Result

Rejected. Equal-language scene minus span is **-1.12** chrF++
`[-2.56, -0.05]`. 2/8 languages improved. TER worse. Gata' on these new
spans is still negative (−1.23).

| Artifact | Path |
|---|---|
| Decision | [`result.md`](result.md) |
| Full run | [`../../benchmark_results/20260826T044353Z-luna-scene-brief-panel-78744a9c`](../../benchmark_results/20260826T044353Z-luna-scene-brief-panel-78744a9c) |
| Smoke (not in the estimate) | [`../../benchmark_results/20260826T044309Z-luna-scene-brief-panel-b11e0833`](../../benchmark_results/20260826T044309Z-luna-scene-brief-panel-b11e0833) |

Each run directory has `manifest.json`, `trials.jsonl`, `construe.jsonl`, and
`analysis.json`. Intent-to-treat keeps four empty cells (one Tzotzil span-parse
miss, one unparseable Kaiwá construal). A complete-output sensitivity is still
negative and is labeled as such in `result.md`.
