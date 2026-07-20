# Budgeted low-resource multilingual model screen

This benchmark compares Claude Fable 5, Claude Sonnet 4.6, and Qwen 3.5 9B
across eight underrepresented target languages. It uses 120 analyzed calls and
never provides more than ten retrieved approved examples. The design is frozen
but has not made any paid API calls.

The full scientific contract and limitations are in
[`research.md`](research.md). Exact configuration is in [`plan.yaml`](plan.yaml).

## Validate the frozen design

Point `EBIBLE_CORPUS_DIR` at a downloaded eBible corpus, then run:

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/low-resource-panel
python benchmarks/low-resource-panel/audit_design.py
```

The expected audit is eight languages and families, four scripts, 24
independent language–verse units, 40 paired model-condition units, and 120
trials. It also checks retrieval nesting, model-invariant prompts, per-model
reasoning settings, and evaluation leakage.

## Run

First run the Assyrian anchor through all three counts and models (nine calls):

```bash
python -m ebiblebench.cli run benchmarks/low-resource-panel --smoke 3 --yes
```

Review actual models, Fable's reasoning setting, failures, truncations, script
compliance, and projected full-run cost. Stop for review if the projection
exceeds $2.00. Then, with explicit approval, run the frozen 120-call screen:

```bash
python -m ebiblebench.cli run benchmarks/low-resource-panel --yes
```

## Analyze

```bash
python benchmarks/low-resource-panel/analyze.py \
  benchmark_results/low-resource-panel/<run-id>
```

The primary comparison uses three ten-example verses per language. A matched
anchor verse per language estimates the directional zero-, three-, and
ten-example curve. The analysis writes `panel-analysis.json` and
`panel-report.md` into the run directory.
