# Four Jev identity screens

Wrong-language confirmation, example gating, clone detection, and name
presence. Gold-blind. Do not merge smoke.

```bash
export TYPESAFE_API_KEY=...

uv run --with typesafe-sdk python3 benchmarks/luna-jev-screens/run.py \
  --smoke 4 --yes

uv run --with typesafe-sdk python3 benchmarks/luna-jev-screens/run.py --yes

uv run python3 benchmarks/luna-jev-screens/analyze.py benchmark_results/<run-id>
```

Wrong-language confirmation passed 64/64. The other three screens
failed. See [`result.md`](result.md).

Slice: [`../../benchmark-data/jev-screens-v1`](../../benchmark-data/jev-screens-v1).
Contract: [`research.md`](research.md).
