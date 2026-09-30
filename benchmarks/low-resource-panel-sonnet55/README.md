# Claude Sonnet 5.5 low-resource extension

This benchmark adds exactly `anthropic/claude-sonnet-5.5` (catalog slug
`anthropic/claude-sonnet-5.5-20260928`, $2/M input, $10/M output) to the frozen
eight-language low-resource panel, reusing the same 40 prompts and decision
screens as [`low-resource-panel-gpt6-luna`](../low-resource-panel-gpt6-luna).

Sonnet 5.5 reasoning is mandatory on OpenRouter, so it runs at `low`, the
lowest supported effort, matching Opus 5.5 and stored Fable 5. Temperature is
omitted and the frozen completion caps are unchanged.

## Validate, run, analyze

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/low-resource-panel-sonnet55
python benchmarks/low-resource-panel-sonnet55/audit_design.py
python -m ebiblebench.cli run benchmarks/low-resource-panel-sonnet55 --smoke 3 --yes
python -m ebiblebench.cli run benchmarks/low-resource-panel-sonnet55 --yes

python benchmarks/low-resource-panel-gpt6-luna/analyze.py \
  benchmark_results/low-resource-panel/20260720T213551Z-5d4f3fd1 \
  benchmark_results/low-resource-panel-frontier/20260721T024042Z-12ad0847 \
  benchmark_results/low-resource-panel-luna/20260721T030758Z-d4408a86 \
  benchmark_results/low-resource-panel-gpt6-luna/20260929T171629Z-c35f8c3f \
  benchmark_results/low-resource-panel-gpt6-sol/20260929T180433Z-05f4177e \
  benchmark_results/low-resource-panel-opus55/20260929T180551Z-d7b22f2b \
  NEW_SONNET55_RUN
```

## Completed result

The three-call smoke and 40-call full run completed on 2026-09-29. All 40 calls
returned `anthropic/claude-sonnet-5.5` via Google with zero reported reasoning
tokens, no failures, and no format repairs.

At ten examples Sonnet 5.5 averaged 33.35 chrF++, eighth of eleven models,
above Kimi K3 (33.01) and Sonnet 4.6 (29.55) but below every GPT-6, GPT-5.6,
and Opus model.

| Contrast at k=10 | chrF++ effect (95% CI) | Screen |
|---|---:|---|
| Sonnet 5.5 − GPT-5.6 Luna | −2.40 `[-5.68, +0.55]` | superiority and −2 noninferiority not passed |
| Sonnet 5.5 − Fable 5 | −4.75 `[-14.63, +4.96]` | superiority not passed |
| Sonnet 5.5 − Terra | −2.18 `[-5.43, +1.29]` | −2 noninferiority not passed |
| Sonnet 5.5 − GPT-6 Sol (not predeclared) | −6.88 `[-11.32, -2.71]` | — |
| Sonnet 5.5 − Opus 5.5 (not predeclared) | −4.54 `[-7.23, -2.06]` | — |
| Sonnet 5.5 − Sonnet 4.6 (not predeclared) | +3.79 `[-1.27, +9.79]` | — |

The 24 ten-example calls cost $0.1492, more than GPT-6 Sol ($0.1137) at a
lower score. The full run cost $0.1935, plus $0.0200 for smoke. Calls ran after
the July comparators, so temporal and provider drift are not controlled.
