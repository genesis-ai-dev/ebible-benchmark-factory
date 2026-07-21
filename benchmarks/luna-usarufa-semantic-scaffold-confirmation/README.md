# Luna Usarufa source-only semantic-scaffold confirmation

This 20-call paired benchmark isolates a frozen English semantic decomposition
from the previously harmful target-side alignment/concordance aid.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate \
  benchmarks/luna-usarufa-semantic-scaffold-confirmation
python benchmarks/luna-usarufa-semantic-scaffold-confirmation/audit_design.py
python -m ebiblebench.cli run \
  benchmarks/luna-usarufa-semantic-scaffold-confirmation \
  --results-root benchmark_results --workers 20 --provider-sort throughput --yes
```

The scaffold file, prompt parent, exact model settings, decision rule, and cost
ceiling are frozen before calls. See `research.md` for the research contract.
