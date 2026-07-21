# Luna Usarufa character-LM selection

This fresh 36-call confirmation generates three exact-prompt Luna translations
for each of twelve Usarufa verses, then selects one using a character 5-gram
model trained only on the 600 approved target translations.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src
python3 benchmarks/luna-usarufa-charlm-selection/audit_design.py
python3 -m ebiblebench.cli run benchmarks/luna-usarufa-charlm-selection \
  --results-root benchmark_results --workers 36 --provider-sort throughput --yes
python3 benchmarks/luna-usarufa-charlm-selection/analyze.py \
  benchmark_results/<run-id>
```

See `research.md` for the exploratory evidence, fixed selector, negative Gata'
control, and conjunctive confirmation rule.

## Result

The selector failed on the fresh sample: -0.29 chrF++
`[-1.55, +0.87]`, 5/12 wins, and TER 4.11 worse. A post-hoc sensitivity check
excluding one unusable `missing?` reference is nearly identical at -0.31
chrF++. See `result.md` and the timestamped raw run.
