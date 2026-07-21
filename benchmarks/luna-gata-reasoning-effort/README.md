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

## Result

Low reasoning failed the fresh screen: -1.50 chrF++ `[-3.10, +0.05]`, 5/15
wins, and TER 1.52 worse. Only 3/15 treatment calls reported any reasoning
tokens; those three also showed no positive indication. See `result.md` and the
timestamped raw run.
