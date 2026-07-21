# Luna Gata' PEV confirmation

This 60-call benchmark confirms or rejects the promising PEV semantic-
explicitation screen on 30 entirely new Gata' verses.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src
python3 benchmarks/luna-gata-english-paraphrase-confirmation/audit_design.py
python3 -m ebiblebench.cli run benchmarks/luna-gata-english-paraphrase-confirmation \
  --results-root benchmark_results --workers 40 --provider-sort throughput --yes
python3 benchmarks/luna-gata-english-paraphrase-confirmation/analyze.py \
  benchmark_results/<run-id>
```

See `research.md` for the frozen confirmation rule and scope limitation.
