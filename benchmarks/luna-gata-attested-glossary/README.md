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

## Result

The compact glossary failed: -1.92 chrF++ `[-5.67, +1.66]` versus a fresh
gold-20 baseline, only 5/10 positive units, and TER worsened by 4.83 points.
The prompt overhead was only 133 tokens, but manual review found wrong-sense and
context-bound morphology errors. See `result.md` for the full decision.
