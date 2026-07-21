# Luna Gata' masked-contrast screen

This 30-call paired benchmark compares 20 ordinary gold examples, 26 ordinary
gold examples, and 20 examples plus three source-only-selected WITH/WITHOUT
contrast pairs. Every arm uses exact GPT-5.6 Luna with reasoning disabled.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src
python3 benchmarks/luna-gata-masked-contrast/audit_design.py
python3 -m ebiblebench.cli run benchmarks/luna-gata-masked-contrast \
  --results-root benchmark_results --workers 30 --provider-sort throughput --yes
python3 benchmarks/luna-gata-masked-contrast/analyze.py benchmark_results/<run-id>
```

See `research.md` for the mechanism, equal-context control, applicability gate,
and frozen decision rule.
