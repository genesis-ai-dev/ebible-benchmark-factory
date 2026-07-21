# Luna Gata' bridge-context screen

This 30-call fresh paired benchmark compares 20 approved Gata' examples alone
with the same prompt plus a same-verse Odia or Hindi meaning reference.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src
python3 benchmarks/luna-gata-bridge-context/audit_design.py
python3 -m ebiblebench.cli run benchmarks/luna-gata-bridge-context \
  --results-root benchmark_results --workers 30 --provider-sort throughput --yes
python3 benchmarks/luna-gata-bridge-context/analyze.py benchmark_results/<run-id>
```

See `research.md` for the bridge rationale, fresh split, and decision rule.
