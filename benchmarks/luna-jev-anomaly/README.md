# Jev wreck flagger

Gold-blind TypeSafe screen on a frozen confirm-v1 slice. Jev scores one
candidate. Code flags when the intact Noul is below 0.5. L0003 is the
paired no-model baseline.

Do not merge smoke into the estimate.

```bash
export TYPESAFE_API_KEY=...
export PYTHONPATH=src

uv run --with typesafe-sdk python3 benchmarks/luna-jev-anomaly/run.py \
  --smoke 4 --yes

uv run --with typesafe-sdk python3 benchmarks/luna-jev-anomaly/run.py --yes

uv run python3 benchmarks/luna-jev-anomaly/analyze.py \
  benchmark_results/<run-id>
```

Rejected as an auto-flag. Intact-Noul **0.77** `[0.70, 0.83]`, clean
accuracy 0.22. Wrong-language diagnostic Noul is the only clean signal.
See [`result.md`](result.md).

Slice: [`../../benchmark-data/gold-corruption-jev-anomaly-v1`](../../benchmark-data/gold-corruption-jev-anomaly-v1).
Contract: [`research.md`](research.md).
