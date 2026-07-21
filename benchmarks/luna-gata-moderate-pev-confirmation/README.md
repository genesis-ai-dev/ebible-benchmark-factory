# Luna Gata' moderate-PEV confirmation

This 48-call fresh benchmark confirms or rejects the outcome-discovered policy
of adding PEV only when its frozen English content-word length is at least 2×
but less than 3× the ULB source length.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src
python3 benchmarks/luna-gata-moderate-pev-confirmation/audit_design.py
python3 -m ebiblebench.cli run benchmarks/luna-gata-moderate-pev-confirmation \
  --results-root benchmark_results --workers 40 --provider-sort throughput --yes
python3 benchmarks/luna-gata-moderate-pev-confirmation/analyze.py \
  benchmark_results/<run-id>
```

See `research.md` for the frozen gate, multiplicity warning, and final decision
rule.

## Result

The gate failed on its fresh sample: -0.86 chrF++ `[-2.58, +0.70]`, 11/24
wins, and TER 1.27 worse. This ends the PEV threshold line. See `result.md` and
the timestamped raw run.
