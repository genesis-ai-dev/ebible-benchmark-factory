# Claude Opus 5.5 low-resource extension

This benchmark adds exactly `anthropic/claude-opus-5.5` (catalog slug
`anthropic/claude-opus-5.5-20260921`, $4/M input, $20/M output) to the frozen
eight-language low-resource panel, reusing the same 40 prompts and decision
screens as [`low-resource-panel-gpt6-luna`](../low-resource-panel-gpt6-luna).

Opus 5.5 reasoning is mandatory on OpenRouter, so it runs at `low`, the lowest
supported effort and the same setting as stored Claude Fable 5. Temperature is
omitted. Completion caps stay at the frozen 256 (Latin) and 768 (non-Latin)
tokens.

## Validate, run, analyze

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/low-resource-panel-opus55
python benchmarks/low-resource-panel-opus55/audit_design.py
python -m ebiblebench.cli run benchmarks/low-resource-panel-opus55 --smoke 3 --yes
python -m ebiblebench.cli run benchmarks/low-resource-panel-opus55 --yes

python benchmarks/low-resource-panel-gpt6-luna/analyze.py \
  benchmark_results/low-resource-panel/20260720T213551Z-5d4f3fd1 \
  benchmark_results/low-resource-panel-frontier/20260721T024042Z-12ad0847 \
  benchmark_results/low-resource-panel-luna/20260721T030758Z-d4408a86 \
  benchmark_results/low-resource-panel-gpt6-luna/20260929T171629Z-c35f8c3f \
  benchmark_results/low-resource-panel-gpt6-sol/20260929T180433Z-05f4177e \
  NEW_OPUS55_RUN
```

## Completed result

The three-call smoke and 40-call full run completed on 2026-09-29. OpenRouter
routed every call with a response to Google as the provider; 948 reasoning
tokens were used across the run. Three zero-example anchor calls failed: two hit
the frozen 256-token cap (Vwanji, Usarufa) and one returned empty output
(Martu Wangka). All 24 ten-example calls succeeded. Failures score zero under
intent-to-treat, which depresses the zero-shot anchor mean (11.14).

At ten examples Opus 5.5 averaged 37.88 chrF++, third of ten models behind
GPT-6 Sol (40.23) and Fable 5 (38.10).

| Contrast at k=10 | chrF++ effect (95% CI) | Screen |
|---|---:|---|
| Opus 5.5 − GPT-5.6 Luna | +2.14 `[-0.69, +5.01]` | superiority not passed; −2 noninferiority passed |
| Opus 5.5 − Fable 5 | −0.21 `[-8.88, +8.29]` | superiority not passed |
| Opus 5.5 − Terra | +2.36 `[-0.55, +5.56]` | −2 noninferiority passed |
| Opus 5.5 − GPT-6 Sol (not predeclared) | −2.34 `[-6.82, +1.66]` | — |
| Opus 5.5 − Opus 4.8 (not predeclared) | +2.54 `[-0.07, +5.66]` | — |

The 24 ten-example calls cost $0.2953, about 2.6× GPT-6 Sol ($0.1137) and 40%
of Fable ($0.7426). The full run cost $0.4175, plus $0.0406 for smoke. Calls ran
after the stored comparators, so temporal and provider drift are not
controlled.
