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

## Completed result

The nine-call smoke and 120-call full extension completed on 2026-07-20/21.
The three models were interleaved with nine workers, reducing the full-run wall
time to about three minutes. Requested and actual model IDs matched for all 120
calls; Opus and Kimi used `low` reasoning and Terra used `none`.

At ten examples, the equal-language-weighted means were:

| Model | Mean chrF++ | Failures | Reported cost |
|---|---:|---:|---:|
| Claude Fable 5 | 38.10 | 2/24 | $0.7426 |
| GPT-5.6 Terra | 35.53 | 0/24 | $0.1475 |
| Claude Opus 4.8 | 35.35 | 0/24 | $0.3689 |
| Kimi K3 | 33.01 | 0/24 | $0.2256 |
| Claude Sonnet 4.6 | 29.55 | 3/24 | $0.2146 |
| Qwen 3.5 9B | 18.79 | 7/24 | $0.0062 |

No exact new model resolved above Fable in the predeclared three-comparison
family. Terra is the strongest observed cost/quality candidate for a new-panel
confirmation, not a demonstrated replacement: Terra minus Fable was −2.57
chrF++ with a 95% interval of `[-11.64, +6.69]`.

The extension itself cost $1.0132 and had two unusable outputs among 120 calls,
both Kimi zero-shot truncations. All 72 new-model ten-example calls succeeded.
The immutable evidence is under
[`benchmark_results/low-resource-panel-frontier`](../../benchmark_results/low-resource-panel-frontier),
including the strict combined report and machine-readable analysis.
