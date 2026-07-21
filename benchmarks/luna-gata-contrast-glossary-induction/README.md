# Luna Gata' contrast-glossary induction

This is the artifact-generation stage for a compact terminology intervention.
It asks exact GPT-5.6 Luna to copy likely focus realizations from frozen approved
contrast pairs, then a separate script will reject anything not literally
attested or compact enough.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src
python3 benchmarks/luna-gata-contrast-glossary-induction/audit_design.py
python3 -m ebiblebench.cli run benchmarks/luna-gata-contrast-glossary-induction \
  --results-root benchmark_results --workers 10 --provider-sort throughput --yes
```

Do not interpret the generic translation metrics for this stage. See
`research.md` for the frozen artifact contract.

The complete stage produced 28 attested entries and two skips for $0.018763.
See `result.md`; downstream quality is tested separately rather than inferred
from these artifact counts.
