# Outcome-blind Gata' source-judge confirmation

This stage adjudicates the ten fresh three-candidate Gata' sets using the
frozen source-grounded choice prompt.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/luna-gata-source-judge-confirmation
python benchmarks/luna-gata-source-judge-confirmation/audit_design.py
python -m ebiblebench.cli run benchmarks/luna-gata-source-judge-confirmation \
  --results-root benchmark_results --workers 10 --provider-sort throughput --yes
PYTHONPATH=src python benchmarks/luna-gata-source-judge-confirmation/analyze.py \
  benchmark_results/<judge-run-id>
```

The candidate file, one format recovery, label schedule, rubric, and decision
rule are frozen before judge calls and before any candidate gold inspection.

## Result

Luna self-adjudication failed to generalize to Gata': −0.70 chrF++ versus the
expected single draw (CI `[-1.79, +0.11]`), only 3/10 positive units, and −1.53
`[-2.86, −0.40]` versus candidate one. It matched the oracle only once. The ten
judge calls cost $0.047162; the full candidate-plus-judge workflow cost
$0.151549.
