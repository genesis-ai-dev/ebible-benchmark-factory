# Sparse-panel few-shot Luna verifier

Gold-blind picker screen on the frozen oracle Best-of-N drafts. Luna sees the
same 20 approved examples the generator had and chooses one of eight
candidates. It never sees the held-out gold.

Do not regenerate candidates. Do not merge the smoke run into the estimate.
The factory `report.md` scores the choice letter against the verse and is not
the estimate; use `analyze.py`.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export OPENROUTER_API_KEY=...
export PYTHONPATH=src

uv run python3 benchmarks/luna-panel-source-judge/audit_design.py
uv run python3 -m ebiblebench validate benchmarks/luna-panel-source-judge

uv run python3 -m ebiblebench run benchmarks/luna-panel-source-judge \
  --smoke 3 --yes --results-root benchmark_results

uv run python3 -m ebiblebench run benchmarks/luna-panel-source-judge \
  --yes --results-root benchmark_results

uv run python3 benchmarks/luna-panel-source-judge/analyze.py \
  benchmark_results/<run-id>
```

## Result

Rejected. Judge − single draw is **+0.41** `[-0.63, +1.54]`, 9% of the
oracle ceiling. See [`result.md`](result.md).

Read [`research.md`](research.md) before treating a rerun as the same study.
The frozen pool is
[`../../benchmark-data/luna-sparse-panel-bon-v1`](../../benchmark-data/luna-sparse-panel-bon-v1).
Do not regenerate it. Later selectors should score against that extract.
