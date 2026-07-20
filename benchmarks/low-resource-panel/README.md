# Low-resource multilingual model panel

This benchmark cheaply compares three model families across 12 underrepresented
target languages. It evaluates both zero-shot translation and translation with
ten retrieved, approved eBible examples. The design is frozen but has not made
any paid API calls.

The full scientific contract, language-selection rationale, estimands, and
decision rules are in [`research.md`](research.md). Exact configuration is in
[`plan.yaml`](plan.yaml).

## Validate the frozen design

Point `EBIBLE_CORPUS_DIR` at a downloaded eBible corpus, then run:

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python benchmarks/low-resource-panel/prepare_data.py --check
python -m ebiblebench.cli validate benchmarks/low-resource-panel
python benchmarks/low-resource-panel/audit_design.py
```

The expected audit is 12 languages, 12 families, 240 multilingual units, six
arms, and 1,440 trials.

## Run

First run one shared source verse in every language (72 calls total):

```bash
python -m ebiblebench.cli run benchmarks/low-resource-panel --smoke 12
```

Review model substitutions, failures, truncations, and projected full-run cost.
Stop for review if the projection exceeds $0.50. Then, with explicit approval,
run the frozen full screen:

```bash
python -m ebiblebench.cli run benchmarks/low-resource-panel
```

## Analyze

```bash
python benchmarks/low-resource-panel/analyze.py \
  benchmark_results/low-resource-panel/<run-id>
```

The analysis weights languages equally and uses hierarchical paired bootstrap
intervals over languages and then held-out verses. It writes
`panel-analysis.json` and `panel-report.md` into the run directory.
