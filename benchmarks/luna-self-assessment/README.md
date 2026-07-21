# Luna translation self-assessment

This 40-call multilingual benchmark asks Luna to translate with twenty approved
examples, then emit a `quality_score` and deterministic `needs_review` flag.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src
python3 benchmarks/luna-self-assessment/audit_design.py
python3 -m ebiblebench.cli run benchmarks/luna-self-assessment \
  --results-root benchmark_results --workers 40 --provider-sort throughput --yes
python3 benchmarks/luna-self-assessment/analyze.py benchmark_results/<run-id>
```

See `research.md` for the score definition, blocked analysis, and distinction
between language-level confidence and per-output discrimination.
