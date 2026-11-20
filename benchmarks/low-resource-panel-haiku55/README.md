# Claude Haiku 5.5 low-resource extension

This benchmark adds exactly `anthropic/claude-haiku-5.5` (catalog slug
`anthropic/claude-haiku-5.5-20261007`, $0.10/M input, $0.50/M output) to the
frozen eight-language low-resource panel, reusing the same 40 prompts and
decision screens as [`low-resource-panel-gpt6-luna`](../low-resource-panel-gpt6-luna).

Haiku 5.5 reasoning is optional on OpenRouter (default `medium`). It runs at
`low` to match the Sonnet 5.5 and Opus 5.5 extensions. Temperature is omitted
and the frozen completion caps are unchanged.

This is the first panel run with per-call wall-clock timing: each trial's
`completion.latency_ms` (final attempt) and `completion.total_latency_ms` (all
attempts, backoff excluded), and `run_wall_time_seconds` in the manifest.

## Validate, run, analyze

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/low-resource-panel-haiku55
python benchmarks/low-resource-panel-haiku55/audit_design.py
python -m ebiblebench.cli run benchmarks/low-resource-panel-haiku55 --smoke 3 --yes
python -m ebiblebench.cli run benchmarks/low-resource-panel-haiku55 --yes

python benchmarks/low-resource-panel-gpt6-luna/analyze.py \
  benchmark_results/low-resource-panel/20260720T213551Z-5d4f3fd1 \
  benchmark_results/low-resource-panel-frontier/20260721T024042Z-12ad0847 \
  benchmark_results/low-resource-panel-luna/20260721T030758Z-d4408a86 \
  benchmark_results/low-resource-panel-gpt6-luna/20260929T171629Z-c35f8c3f \
  benchmark_results/low-resource-panel-gpt6-sol/20260929T180433Z-05f4177e \
  benchmark_results/low-resource-panel-opus55/20260929T180551Z-d7b22f2b \
  benchmark_results/low-resource-panel-sonnet55/20260929T181509Z-5a47d3c0 \
  benchmark_results/low-resource-panel-gpt61-sol/20260930T010642Z-e5451e88 \
  benchmark_results/low-resource-panel-haiku55/20261007T235846Z-64148b38
```

## Completed result

The three-call smoke and 40-call full run completed on 2026-10-07 UTC. Every
call with a response returned `anthropic/claude-haiku-5.5` from Amazon Bedrock.
The run used 1,892 reasoning tokens. All 24 ten-example calls succeeded. Eight
anchor calls failed:

- Five zero-example calls returned empty content on all four attempts (Martu
  Wangka, Tzotzil, Kaiwá, Assyrian Neo-Aramaic, Vwanji).
- Three calls hit the frozen cap after spending most of it on reasoning: Gata'
  zero-example and three-example (768), and Usarufa zero-example (256).

Failures score zero under intent-to-treat, so the zero-example anchor mean
(0.95) is not interpretable as translation quality.

At ten examples Haiku 5.5 averaged 25.62 chrF++ `[22.50, 29.19]`
(language-then-verse bootstrap of the absolute mean), twelfth of thirteen
models. It ranks above Qwen 3.5 9B (18.79) and below Sonnet 4.6 (29.55).

| Contrast at 10 examples | chrF++ effect (95% CI) | Screen |
|---|---:|---|
| Haiku 5.5 − GPT-5.6 Luna | −10.13 `[-15.42, -5.26]` | superiority and −2 noninferiority not passed |
| Haiku 5.5 − Fable 5 | −12.47 `[-22.68, -1.68]` | superiority not passed |
| Haiku 5.5 − Terra | −9.91 `[-14.14, -5.45]` | −2 noninferiority not passed |
| Haiku 5.5 − Sonnet 4.6 (not predeclared) | −3.93 `[-10.67, +3.59]` | — |
| Haiku 5.5 − Qwen 3.5 9B (not predeclared) | +6.83 `[+0.04, +14.36]` | — |
| Haiku 5.5 − Sonnet 5.5 (not predeclared) | −7.73 `[-12.25, -3.82]` | — |
| Haiku 5.5 − GPT-6 Luna (not predeclared) | −10.59 `[-16.68, -4.78]` | — |

The 24 ten-example calls cost $0.0073, close to GPT-6 Luna ($0.0056), which
scored 10.6 chrF++ higher. The full run cost $0.0141, plus $0.0015 for smoke.
Per-call latency across the 40 full-run calls had a median of 2.18 s and a p90
of 5.26 s. For the 24 ten-example calls it was 2.00 s median and 2.98 s p90.
The full run's wall time with 8 workers was 47.5 s. Calls ran after the stored
comparators, so temporal and provider drift are not controlled.
