# Luna oracle Best-of-N screen

Ceiling test: generate eight independent Luna translations, then let gold chrF++
pick the best. No production picker is tested here.

```bash
export EBIBLE_CORPUS_DIR=/Users/daniellosey/Frontier/EBibleBenchmarks/corpus
PYTHONPATH=src python3 benchmarks/luna-oracle-best-of-n/prepare_data.py
PYTHONPATH=src python3 benchmarks/luna-oracle-best-of-n/audit_design.py
ebiblebench validate benchmarks/luna-oracle-best-of-n
ebiblebench run benchmarks/luna-oracle-best-of-n --smoke 3 --yes
ebiblebench run benchmarks/luna-oracle-best-of-n --yes
PYTHONPATH=src python3 benchmarks/luna-oracle-best-of-n/analyze.py RUN_DIR
```
