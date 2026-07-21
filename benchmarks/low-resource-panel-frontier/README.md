# Exact frontier-model low-resource extension

This benchmark adds exactly `anthropic/claude-opus-4.8`,
`moonshotai/kimi-k3`, and `openai/gpt-5.6-terra` to the frozen eight-language
low-resource panel. It preserves the original held-out verses, approved
retrieval pool, prompts, and 0/3/10 allocation.

See [`research.md`](research.md) for the preregistered comparisons and claim
limits. The stored incumbent run is
[`benchmark_results/low-resource-panel/20260720T213551Z-5d4f3fd1`](../../benchmark_results/low-resource-panel/20260720T213551Z-5d4f3fd1).

## Validate

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/low-resource-panel-frontier
python benchmarks/low-resource-panel-frontier/audit_design.py
```

Expected: eight languages/families, 24 source units, 40 paired condition units,
three exact model arms, and 120 trials with no validation warnings.

## Execute

Run the separate nine-call Assyrian smoke first:

```bash
python -m ebiblebench.cli run benchmarks/low-resource-panel-frontier \
  --smoke 3 --yes
```

After checking actual model IDs, reasoning effort, completion caps, failures,
and projected cost, run all 120 trials with nine concurrent workers:

```bash
python -m ebiblebench.cli run benchmarks/low-resource-panel-frontier --yes
```

## Analyze

Analyze the new run alone, then combine it with the immutable incumbent run:

```bash
python benchmarks/low-resource-panel-frontier/analyze.py NEW_RUN
python benchmarks/low-resource-panel-frontier/analyze_combined.py \
  benchmark_results/low-resource-panel/20260720T213551Z-5d4f3fd1 \
  NEW_RUN
```

The combined analyzer first proves cross-run equality of source/reference,
prompt hash, retrieval indices, corpus hash, count, and anchor metadata before
computing the frozen new-model-minus-Fable primary family.
