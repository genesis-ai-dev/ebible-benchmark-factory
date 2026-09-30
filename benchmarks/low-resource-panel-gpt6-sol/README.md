# GPT-6 Sol low-resource extension

This benchmark adds exactly `openai/gpt-6-sol` (catalog slug
`openai/gpt-6-sol-20260922`, $2/M input, $10/M output) to the frozen
eight-language low-resource panel, reusing the same 40 prompts and decision
screens as [`low-resource-panel-gpt6-luna`](../low-resource-panel-gpt6-luna).
Reasoning is off (`none`, the lowest supported effort) and temperature is
omitted.

## Validate, run, analyze

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/low-resource-panel-gpt6-sol
python benchmarks/low-resource-panel-gpt6-sol/audit_design.py
python -m ebiblebench.cli run benchmarks/low-resource-panel-gpt6-sol --smoke 3 --yes
python -m ebiblebench.cli run benchmarks/low-resource-panel-gpt6-sol --yes

python benchmarks/low-resource-panel-gpt6-luna/analyze.py \
  benchmark_results/low-resource-panel/20260720T213551Z-5d4f3fd1 \
  benchmark_results/low-resource-panel-frontier/20260721T024042Z-12ad0847 \
  benchmark_results/low-resource-panel-luna/20260721T030758Z-d4408a86 \
  benchmark_results/low-resource-panel-gpt6-luna/20260929T171629Z-c35f8c3f \
  NEW_GPT6_SOL_RUN
```

## Completed result

The three-call smoke and 40-call full run completed on 2026-09-29. All 40 calls
returned `openai/gpt-6-sol` from OpenAI with zero reasoning tokens, no failures,
and no format repairs.

At ten examples GPT-6 Sol averaged 40.23 chrF++, first of nine models, ahead of
Fable 5 (38.10) and GPT-6 Luna (36.22).

| Contrast at k=10 | chrF++ effect (95% CI) | Screen |
|---|---:|---|
| GPT-6 Sol − GPT-5.6 Luna | +4.48 `[+0.83, +8.46]` | superiority passed |
| GPT-6 Sol − Fable 5 | +2.13 `[-7.26, +10.97]` | superiority not passed |
| GPT-6 Sol − Terra | +4.70 `[+0.75, +10.23]` | −2 noninferiority passed |
| GPT-6 Sol − GPT-6 Luna (not predeclared) | +4.01 `[+0.48, +7.92]` | — |

Sol is the first model on this panel to clear a superiority screen. It did not
separate from Fable. Its matched anchor curve is 19.89 → 34.70 → 36.68 chrF++
for 0 → 3 → 10 examples, with most of the gain by three examples.

The 24 ten-example calls cost $0.1137, about 20× GPT-6 Luna ($0.0056) and
about 15% of Fable ($0.7426). The full run cost $0.1444, plus $0.0189 for
smoke. Calls ran after the stored comparators, so temporal and provider drift
are not controlled; confirm on new languages before changing defaults.
