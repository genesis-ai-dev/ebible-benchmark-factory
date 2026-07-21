# Gata' MetricX-QE selection diagnostic

This offline diagnostic scored the 20 stored outputs from
`20260721T194051Z-luna-gata-differential-lexicon-35685941` using reference-free
MetricX-24 Hybrid-QE. No translation was regenerated and the gold Gata'
references were not passed to MetricX.

The scorer uses Google's official `metricx24` code pinned at commit
`fc4978eb064670f7cc33e93ea4f52d38396b8ae6`, model
`google/metricx-24-hybrid-large-v2p6-bfloat16`, and tokenizer
`google/mt5-large`.

```bash
export PYTHONPATH=/path/to/pinned/metricx:src
python3 benchmarks/luna-gata-metricx-selection/score_metricx_qe.py RUN_DIRECTORY
```

See `result.md` for why this did not advance to a paid multi-candidate screen.
