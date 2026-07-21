# GPT-5.6 Luna low-resource extension

This benchmark adds exactly `openai/gpt-5.6-luna` to the frozen eight-language
low-resource panel. It reconstructs the same 40 prompt conditions used for the
existing models: eight zero-shot anchors, eight three-shot anchors, and 24
ten-shot evaluations.

Luna runs with reasoning explicitly disabled and no temperature parameter. The
primary quality screen compares Luna with stored Claude Fable 5. A separate
economic screen compares Luna with stored GPT-5.6 Terra using a predeclared
−2 chrF noninferiority margin.

## Validate and run

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/low-resource-panel-luna
python benchmarks/low-resource-panel-luna/audit_design.py

python -m ebiblebench.cli run benchmarks/low-resource-panel-luna \
  --smoke 3 --yes
python -m ebiblebench.cli run benchmarks/low-resource-panel-luna --yes
```

The full run uses eight concurrent workers. Smoke data stays separate.

## Analyze

```bash
python benchmarks/low-resource-panel-luna/analyze_combined.py \
  benchmark_results/low-resource-panel/20260720T213551Z-5d4f3fd1 \
  benchmark_results/low-resource-panel-frontier/20260721T024042Z-12ad0847 \
  NEW_LUNA_RUN
```

The analyzer verifies the original, frontier, and Luna manifests, prompt
hashes, sources, references, retrieval indices, selection hashes, and corpus
hashes before computing any effects.
