# Luna Gata' English-paraphrase screen

This 30-call fresh paired benchmark compares 20 approved Gata' examples alone
with the same prompt plus an FBV or PEV same-verse English meaning reference.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src
python3 benchmarks/luna-gata-english-paraphrase/audit_design.py
python3 -m ebiblebench.cli run benchmarks/luna-gata-english-paraphrase \
  --results-root benchmark_results --workers 30 --provider-sort throughput --yes
python3 benchmarks/luna-gata-english-paraphrase/analyze.py benchmark_results/<run-id>
```

See `research.md` for the fresh split, scope limitation, and decision rule.

## Result

FBV failed at -1.27 chrF++ and 3/10 wins. PEV produced the first substantive
non-example signal in the Gata' line: +2.72 `[-1.49, +6.44]`, 7/10 wins, and no
copied explanation. It is not yet confirmed because TER worsened by 0.22 and
the interval remains wide. See `result.md` and the timestamped raw run.
