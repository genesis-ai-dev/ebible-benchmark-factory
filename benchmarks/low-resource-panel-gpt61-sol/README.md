# GPT-6.1 Sol low-resource extension

This benchmark adds exactly `openai/gpt-6.1-sol` (catalog slug
`openai/gpt-6.1-sol-20260929`, $2/M input, $10/M output) to the frozen
eight-language low-resource panel, reusing the same 40 prompts and decision
screens as [`low-resource-panel-gpt6-luna`](../low-resource-panel-gpt6-luna).

Unlike GPT-6 Sol, GPT-6.1 Sol does not support `reasoning_effort: none`, so it
runs at `low`, the lowest supported effort. Temperature is omitted and the
frozen completion caps (256 Latin, 768 non-Latin) are unchanged.

## Validate, run, analyze

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/low-resource-panel-gpt61-sol
python benchmarks/low-resource-panel-gpt61-sol/audit_design.py
python -m ebiblebench.cli run benchmarks/low-resource-panel-gpt61-sol --smoke 3 --yes
python -m ebiblebench.cli run benchmarks/low-resource-panel-gpt61-sol --yes

python benchmarks/low-resource-panel-gpt6-luna/analyze.py \
  benchmark_results/low-resource-panel/20260720T213551Z-5d4f3fd1 \
  benchmark_results/low-resource-panel-frontier/20260721T024042Z-12ad0847 \
  benchmark_results/low-resource-panel-luna/20260721T030758Z-d4408a86 \
  benchmark_results/low-resource-panel-gpt6-luna/20260929T171629Z-c35f8c3f \
  benchmark_results/low-resource-panel-gpt6-sol/20260929T180433Z-05f4177e \
  benchmark_results/low-resource-panel-opus55/20260929T180551Z-d7b22f2b \
  benchmark_results/low-resource-panel-sonnet55/20260929T181509Z-5a47d3c0 \
  NEW_GPT61_SOL_RUN
```

## Completed result

The three-call smoke and 40-call full run completed on 2026-09-30 UTC. All
calls returned `openai/gpt-6.1-sol` from OpenAI; the run used 2,347 reasoning
tokens. Four Latin-script anchor calls (three zero-example, one three-example)
were truncated at the frozen 256-token cap after spending 164–250 tokens on
reasoning. They score zero under intent-to-treat and depress the anchor curve.
All 24 ten-example calls succeeded.

At ten examples GPT-6.1 Sol averaged 41.51 chrF++, first of twelve models,
ahead of GPT-6 Sol (40.23) and Fable 5 (38.10).

| Contrast at k=10 | chrF++ effect (95% CI) | Screen |
|---|---:|---|
| GPT-6.1 Sol − GPT-5.6 Luna | +5.76 `[+2.06, +9.48]` | superiority passed |
| GPT-6.1 Sol − Fable 5 | +3.41 `[-6.63, +13.10]` | superiority not passed |
| GPT-6.1 Sol − Terra | +5.98 `[+2.54, +10.21]` | −2 noninferiority passed |
| GPT-6.1 Sol − GPT-6 Sol (not predeclared) | +1.28 `[-1.42, +4.00]` | — |
| GPT-6.1 Sol − Opus 5.5 (not predeclared) | +3.63 `[+0.17, +7.14]` | — |

The 24 ten-example calls cost $0.1148, essentially the same as GPT-6 Sol
($0.1137). The full run cost $0.1772, plus $0.0199 for smoke. The mandatory
reasoning interacts with the frozen 256-token cap; production use should raise
the cap for this model.
