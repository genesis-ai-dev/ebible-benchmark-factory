# Luna Gata' cycle-selection diagnostic

This 20-call diagnostic independently backtranslates two frozen Gata'
candidates per unit and uses English reconstruction chrF++ as a reference-free
forward-candidate selector.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src
python3 benchmarks/luna-gata-cycle-selection-diagnostic/audit_design.py
python3 -m ebiblebench.cli run benchmarks/luna-gata-cycle-selection-diagnostic \
  --results-root benchmark_results --workers 20 --provider-sort throughput --yes
python3 benchmarks/luna-gata-cycle-selection-diagnostic/analyze.py benchmark_results/<run-id>
```

See `research.md` for the no-source-leakage contract and advancement rule.

## Result

The diagnostic failed: -0.74 forward chrF++ `[-2.78, +1.02]` versus random
selection, 6/10 oracle matches, and it selected the known Holy-Spirit semantic
regression after backtranslating that error as “evil spirit.” See `result.md`.
