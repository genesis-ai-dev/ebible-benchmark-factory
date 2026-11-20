# GPT-6.1 Terra low-resource extension

This benchmark adds exactly `openai/gpt-6.1-terra` (catalog slug
`openai/gpt-6.1-terra-20261026`) to the frozen eight-language low-resource
panel, reusing the same 40 prompts and decision screens as
[`low-resource-panel-gpt6-luna`](../low-resource-panel-gpt6-luna). Reasoning is
off (`none`) and temperature is omitted.

## Provider routing

The OpenRouter account's zero-data-retention policy excludes OpenAI's own
endpoint for this model, so the first smoke run was rejected before reaching
the model (kept as `smoke-blocked-*`). The plan therefore sets
`execution.provider_routing` to `only: ["azure/eu"]` with fallbacks disabled,
paying Azure EU's regional rate ($1.20/M input, $6/M output instead of $1/$5).
Earlier OpenAI-model extensions were served by OpenAI or Azure without pinning,
so this run differs from them in provider as well as model.

## Validate, run, analyze

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/low-resource-panel-gpt61-terra
python benchmarks/low-resource-panel-gpt61-terra/audit_design.py
python -m ebiblebench.cli run benchmarks/low-resource-panel-gpt61-terra --smoke 3 --yes
python -m ebiblebench.cli run benchmarks/low-resource-panel-gpt61-terra --yes

python benchmarks/low-resource-panel-gpt6-luna/analyze.py \
  benchmark_results/low-resource-panel/20260720T213551Z-5d4f3fd1 \
  benchmark_results/low-resource-panel-frontier/20260721T024042Z-12ad0847 \
  benchmark_results/low-resource-panel-luna/20260721T030758Z-d4408a86 \
  benchmark_results/low-resource-panel-gpt6-luna/20260929T171629Z-c35f8c3f \
  benchmark_results/low-resource-panel-gpt6-sol/20260929T180433Z-05f4177e \
  benchmark_results/low-resource-panel-opus55/20260929T180551Z-d7b22f2b \
  benchmark_results/low-resource-panel-sonnet55/20260929T181509Z-5a47d3c0 \
  benchmark_results/low-resource-panel-gpt61-sol/20260930T010642Z-e5451e88 \
  benchmark_results/low-resource-panel-mercury3/20261020T020811Z-eb23a25a \
  NEW_GPT61_TERRA_RUN
```

## Completed result

The routed smoke and 40-call full run completed on 2026-10-28. All 40 calls
returned `openai/gpt-6.1-terra` from Azure with zero reasoning tokens, no
failures, and no format repairs.

At ten examples GPT-6.1 Terra averaged 37.89 chrF++, fourth of fourteen models,
level with Opus 5.5 (37.88) and just below Fable 5 (38.10).

| Contrast at k=10 | chrF++ effect (95% CI) | Screen |
|---|---:|---|
| GPT-6.1 Terra − GPT-5.6 Luna | +2.14 `[-0.58, +5.23]` | superiority not passed; −2 noninferiority passed |
| GPT-6.1 Terra − Fable 5 | −0.21 `[-8.22, +7.16]` | superiority not passed |
| GPT-6.1 Terra − GPT-5.6 Terra | +2.36 `[-1.79, +7.46]` | −2 noninferiority passed |
| GPT-6.1 Terra − GPT-6.1 Sol (not predeclared) | −3.62 `[-7.85, +0.85]` | — |
| GPT-6.1 Terra − Opus 5.5 (not predeclared) | +0.00 `[-3.15, +3.31]` | — |

The 24 ten-example calls cost $0.0675 at the Azure EU rate, about 60% of
GPT-6.1 Sol ($0.1148) and under a quarter of Opus 5.5 ($0.2953). The full run
cost $0.0859, plus $0.0112 for the routed smoke.
