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

## Result

Fable was dramatically better on Revelation 6:13 and roughly tied with the
best Luna draft on Acts 10:12. Across the two deliberately selected cases it
scored 25.80 chrF++ versus Luna's 18.88 expected-draw mean, but cost $0.0881.
See `result.md` for the qualitative inspection and limitations.
