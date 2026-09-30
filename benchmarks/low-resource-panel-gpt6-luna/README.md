# GPT-6 Luna low-resource extension

This benchmark adds exactly `openai/gpt-6-luna` (catalog slug
`openai/gpt-6-luna-20260922`, $0.10/M input, $0.50/M output) to the frozen
eight-language low-resource panel. It reconstructs the same 40 prompts used for
every stored model and verifies each prompt hash against the parent run.

Reasoning is disabled and temperature is omitted, exactly as for GPT-5.6 Luna.
The primary screen compares GPT-6 Luna with stored GPT-5.6 Luna; the Fable
superiority and Terra −2 chrF noninferiority screens are carried over.

## Validate and run

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/low-resource-panel-gpt6-luna
python benchmarks/low-resource-panel-gpt6-luna/audit_design.py
python -m ebiblebench.cli run benchmarks/low-resource-panel-gpt6-luna --smoke 3 --yes
python -m ebiblebench.cli run benchmarks/low-resource-panel-gpt6-luna --yes
```

## Analyze

```bash
python benchmarks/low-resource-panel-gpt6-luna/analyze.py \
  benchmark_results/low-resource-panel/20260720T213551Z-5d4f3fd1 \
  benchmark_results/low-resource-panel-frontier/20260721T024042Z-12ad0847 \
  benchmark_results/low-resource-panel-luna/20260721T030758Z-d4408a86 \
  NEW_GPT6_LUNA_RUN
```

## Completed result

The three-call smoke and 40-call full run completed on 2026-09-29. All 40 calls
returned `openai/gpt-6-luna` from OpenAI with zero reasoning tokens and no
failures; one output needed a local wrapper-tag repair.

At ten examples GPT-6 Luna averaged 36.22 chrF++, second of eight models behind
Fable (38.10) and just above GPT-5.6 Luna (35.75) and Terra (35.53).

| Contrast at k=10 | chrF++ effect (95% CI) | Screen |
|---|---:|---|
| GPT-6 Luna − GPT-5.6 Luna | +0.47 `[-2.42, +3.77]` | superiority and −2 noninferiority not passed |
| GPT-6 Luna − Fable 5 | −1.88 `[-9.58, +6.23]` | superiority not passed |
| GPT-6 Luna − Terra | +0.69 `[-2.27, +4.26]` | −2 noninferiority not passed |

No predeclared screen passed. The point estimates favor GPT-6 Luna over every
model except Fable, but 24 verses cannot separate differences of this size.
Context still matters strongly: the matched anchor curve is 15.25 → 29.45 →
36.71 chrF++ for 0 → 3 → 10 examples.

The 24 ten-example calls cost $0.0056, versus $0.0519 for GPT-5.6 Luna and
$0.7426 for Fable. The full run cost $0.0071, plus $0.0009 for smoke. Calls ran
about two months after the stored comparators, so temporal and provider drift
are not controlled. Evidence is under
[`benchmark_results/low-resource-panel-gpt6-luna`](../../benchmark_results/low-resource-panel-gpt6-luna).
