# Luna source-grounded candidate-judge screen

This 12-call exploratory extension asks exact Luna to choose among each frozen
three-candidate Usarufa set using the English source and approved examples.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/luna-usarufa-source-judge-screen
python benchmarks/luna-usarufa-source-judge-screen/audit_design.py
python -m ebiblebench.cli run benchmarks/luna-usarufa-source-judge-screen \
  --results-root benchmark_results --workers 12 --provider-sort throughput --yes
PYTHONPATH=src python benchmarks/luna-usarufa-source-judge-screen/analyze.py \
  benchmark_results/<judge-run-id>
```

The balanced candidate-label schedule and anti-repetition/source-adequacy rubric
are frozen before calls. A positive result remains exploratory and requires a
fresh candidate set.

## Result

The judge passed the exploratory rule: +1.04 chrF++ over the expected single
draw (CI `[+0.14, +1.77]`), 11/12 positive units, 6/12 oracle matches, and only
5/12 longest-candidate matches. It rejected the visibly repetitive Revelation
19:4 MBR choice. The 12 calls cost $0.034710. A different-language end-to-end
confirmation is required.
