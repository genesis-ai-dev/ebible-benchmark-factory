# Luna Gata' source-window screen

This 24-call fresh paired benchmark compares 20 approved Gata' examples alone
with the identical prompt plus three preceding and three following English
source verses. It tests a production-safe context aid that never uses adjacent
target drafts.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src
python3 benchmarks/luna-gata-source-window/audit_design.py
python3 -m ebiblebench.cli run benchmarks/luna-gata-source-window \
  --results-root benchmark_results --workers 24 --provider-sort throughput --yes
python3 benchmarks/luna-gata-source-window/analyze.py benchmark_results/<run-id>
```

See `research.md` for the frozen split and decision rule.

## Result

The fixed source window failed: -0.13 mean chrF++ `[-2.43, +2.64]`, only 4/12
wins, and no resolved TER effect. No neighboring verse was accidentally
translated. See `result.md` and the timestamped raw run.
