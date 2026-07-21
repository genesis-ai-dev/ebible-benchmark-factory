# GPT-5.6 Luna low-resource extension

This benchmark adds exactly `openai/gpt-5.6-luna` to the frozen eight-language
low-resource panel. It reconstructs the same 40 prompt conditions used for the
existing models: eight zero-shot anchors, eight three-shot anchors, and 24
ten-shot evaluations.

Luna runs with reasoning explicitly disabled and no temperature parameter. The
primary quality screen compares Luna with stored Claude Fable 5. A separate
economic screen compares Luna with stored GPT-5.6 Terra using a predeclared
−2 chrF noninferiority margin.

## Validate and run

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/low-resource-panel-luna
python benchmarks/low-resource-panel-luna/audit_design.py

python -m ebiblebench.cli run benchmarks/low-resource-panel-luna \
  --smoke 3 --yes
python -m ebiblebench.cli run benchmarks/low-resource-panel-luna --yes
```

The full run uses eight concurrent workers. Smoke data stays separate.

## Analyze

```bash
python benchmarks/low-resource-panel-luna/analyze_combined.py \
  benchmark_results/low-resource-panel/20260720T213551Z-5d4f3fd1 \
  benchmark_results/low-resource-panel-frontier/20260721T024042Z-12ad0847 \
  NEW_LUNA_RUN
```

The analyzer verifies the original, frontier, and Luna manifests, prompt
hashes, sources, references, retrieval indices, selection hashes, and corpus
hashes before computing any effects.

## Completed result

The three-call smoke and 40-call full run completed on 2026-07-20/21. All calls
returned the exact `openai/gpt-5.6-luna` model from Azure with reasoning tokens
at zero. All 40 full-run outputs were usable; one fully tagged translation had
a `content_filter` finish reason but was complete and scored normally. Four
other outputs omitted only the requested wrapper tag and were repaired locally
without another model call.

At ten examples Luna averaged 35.75 chrF++, numerically just above Terra's
35.53 and below Fable's 38.10. Luna minus Terra was +0.22 with a 95% interval
of `[-2.87, +3.57]`; this narrowly missed the predeclared −2 chrF
noninferiority screen. Luna minus Fable was −2.35 `[-9.81, +5.36]`, so Luna did
not clear the quality-incumbent screen either.

Excluding the four locally repaired outputs left Luna minus Terra essentially
unchanged at +0.07 `[-3.23, +3.58]`; this post-hoc diagnostic does not replace
the intent-to-treat result.

Luna's 24 ten-example calls cost $0.0519, versus $0.1475 for stored Terra and
$0.7426 for Fable. The complete Luna run cost $0.0687, plus $0.0094 for smoke.
The immutable evidence is under
[`benchmark_results/low-resource-panel-luna`](../../benchmark_results/low-resource-panel-luna).
