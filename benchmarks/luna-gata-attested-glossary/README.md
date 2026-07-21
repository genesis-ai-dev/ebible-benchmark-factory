# Luna Gata' attested-glossary screen

This 20-call paired development benchmark compares a fresh 20-gold-example Luna
baseline with the identical prompt plus a compact glossary distilled from
source-only-selected contrast pairs. No complete contrast row is included.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src
python3 benchmarks/luna-gata-attested-glossary/audit_design.py
python3 -m ebiblebench.cli run benchmarks/luna-gata-attested-glossary \
  --results-root benchmark_results --workers 20 --provider-sort throughput --yes
python3 benchmarks/luna-gata-attested-glossary/analyze.py benchmark_results/<run-id>
```

See `research.md` for the frozen estimand, success rule, and post-hoc claim
boundary.
