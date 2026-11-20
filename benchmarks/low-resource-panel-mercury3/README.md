# Mercury 3 low-resource extension

This benchmark adds exactly `inception/mercury-3` (catalog slug
`inception/mercury-3-20261019`, $0.10/M input, $0.35/M output) to the frozen
eight-language low-resource panel, reusing the same 40 prompts and decision
screens as [`low-resource-panel-gpt6-luna`](../low-resource-panel-gpt6-luna).
Reasoning is off (`none`, the lowest supported effort) and temperature is
omitted.

## Validate, run, analyze

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/low-resource-panel-mercury3
python benchmarks/low-resource-panel-mercury3/audit_design.py
python -m ebiblebench.cli run benchmarks/low-resource-panel-mercury3 --smoke 3 --yes
python -m ebiblebench.cli run benchmarks/low-resource-panel-mercury3 --yes

python benchmarks/low-resource-panel-gpt6-luna/analyze.py \
  benchmark_results/low-resource-panel/20260720T213551Z-5d4f3fd1 \
  benchmark_results/low-resource-panel-frontier/20260721T024042Z-12ad0847 \
  benchmark_results/low-resource-panel-luna/20260721T030758Z-d4408a86 \
  benchmark_results/low-resource-panel-gpt6-luna/20260929T171629Z-c35f8c3f \
  benchmark_results/low-resource-panel-gpt6-sol/20260929T180433Z-05f4177e \
  benchmark_results/low-resource-panel-opus55/20260929T180551Z-d7b22f2b \
  benchmark_results/low-resource-panel-sonnet55/20260929T181509Z-5a47d3c0 \
  benchmark_results/low-resource-panel-gpt61-sol/20260930T010642Z-e5451e88 \
  NEW_MERCURY3_RUN
```

## Completed result

The three-call smoke and 40-call full run completed on 2026-10-20 UTC. All
calls returned `inception/mercury-3` from Inception with zero reasoning tokens.
One ten-example Limbu call degenerated into a repeated token and was truncated
at the 768-token cap; it scores zero under intent-to-treat.

At ten examples Mercury 3 averaged 28.01 chrF++, twelfth of thirteen models,
above only Qwen 3.5 9B (18.79).

| Contrast at k=10 | chrF++ effect (95% CI) | Screen |
|---|---:|---|
| Mercury 3 − GPT-5.6 Luna | −7.74 `[-14.13, -3.09]` | superiority and −2 noninferiority not passed |
| Mercury 3 − Fable 5 | −10.08 `[-19.32, -0.75]` | superiority not passed |
| Mercury 3 − Terra | −7.52 `[-14.06, -1.48]` | −2 noninferiority not passed |
| Mercury 3 − GPT-6 Luna (not predeclared) | −8.21 `[-15.25, -2.64]` | — |
| Mercury 3 − Qwen 3.5 9B (not predeclared) | +9.22 `[+0.29, +19.45]` | — |

The 24 ten-example calls cost $0.0048, slightly below GPT-6 Luna ($0.0056),
which scores about eight chrF++ higher. The full run cost $0.0060, plus
$0.0006 for smoke.
