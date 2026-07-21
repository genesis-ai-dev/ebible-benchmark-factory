# Fable on two Usarufa hard cases

Two exact-prompt, post-hoc qualitative comparisons against the existing
20-example Luna candidate trios.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src
python3 benchmarks/fable-usarufa-hard-cases/audit_design.py
python3 -m ebiblebench.cli run benchmarks/fable-usarufa-hard-cases \
  --results-root benchmark_results --workers 2 --provider-sort throughput --yes
```

See `research.md` for the strict claim boundary.
