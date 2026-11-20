# Jev selector on the frozen 8-draw pool

Gold-blind TypeSafe screen. Jev scores each of the eight frozen Luna drafts
with a source-adequacy Noul. Code picks the highest noul. A listwise Choice
is recorded only as a diagnostic.

Do not regenerate candidates. Do not merge smoke into the estimate.

```bash
export TYPESAFE_API_KEY=...
export PYTHONPATH=src

uv run --with typesafe-sdk python3 benchmarks/luna-panel-jev-selector/run.py \
  --smoke 3 --yes

uv run --with typesafe-sdk python3 benchmarks/luna-panel-jev-selector/run.py --yes

uv run python3 benchmarks/luna-panel-jev-selector/analyze.py \
  benchmark_results/<run-id>
```

## Result

Rejected as an auto-picker. Noul-argmax **−0.05** `[-1.18, +1.15]`. Listwise
Choice +0.52, same band as Luna. See [`result.md`](result.md).

Pool: [`../../benchmark-data/luna-sparse-panel-bon-v1`](../../benchmark-data/luna-sparse-panel-bon-v1).
Contract: [`research.md`](research.md).
