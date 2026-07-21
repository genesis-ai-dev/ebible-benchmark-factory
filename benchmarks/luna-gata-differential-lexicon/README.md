# Luna Gata' repeated differential-lexicon screen

This 20-call paired benchmark tests one high-confidence target string induced
from several context-similar WITH-focus translations and unique source-matched
WITHOUT controls. It uses ten fresh outcome-blind Gata' verses and identical 20
gold examples in both arms.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src
python3 benchmarks/luna-gata-differential-lexicon/audit_design.py
python3 -m ebiblebench.cli run benchmarks/luna-gata-differential-lexicon \
  --results-root benchmark_results --workers 20 --provider-sort throughput --yes
python3 benchmarks/luna-gata-differential-lexicon/analyze.py benchmark_results/<run-id>
```

See `research.md` for the alignment mechanism, fresh selection, thresholds,
and claim boundary.

## Result

The fresh method failed: -0.86 chrF++ `[-4.82, +3.05]`, 5/10 positive units,
and a major unclean-to-Holy-Spirit semantic regression. The small +1.66 TER
improvement was unresolved. See `result.md` for the complete decision.
