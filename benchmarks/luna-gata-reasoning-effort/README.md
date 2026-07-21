# Luna Gata' reasoning-effort screen

This 30-call fresh benchmark compares byte-identical 20-example prompts with
Luna reasoning explicitly disabled versus `low`.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src
python3 benchmarks/luna-gata-reasoning-effort/audit_design.py
python3 -m ebiblebench.cli run benchmarks/luna-gata-reasoning-effort \
  --results-root benchmark_results --workers 30 --provider-sort throughput --yes
python3 benchmarks/luna-gata-reasoning-effort/analyze.py benchmark_results/<run-id>
```

See `research.md` for the frozen manipulation and decision rule.
