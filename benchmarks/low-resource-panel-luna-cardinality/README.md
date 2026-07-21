# GPT-5.6 Luna: 10, 15, or 20 examples

This benchmark tests whether Luna continues to benefit from more retrieved gold
examples after ten. It reuses all 24 frozen verses from the eight-language
panel and runs 10, 15, and 20 examples contemporaneously on every verse.

The retrievals are nested: ten is the prefix of fifteen, and fifteen is the
prefix of twenty. The reconstructed ten-example prompts must also be byte-
identical to the previous Luna run before validation succeeds.

## Validate and run

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/low-resource-panel-luna-cardinality
python benchmarks/low-resource-panel-luna-cardinality/audit_design.py

python -m ebiblebench.cli run benchmarks/low-resource-panel-luna-cardinality \
  --smoke 1 --yes
python -m ebiblebench.cli run benchmarks/low-resource-panel-luna-cardinality --yes
```

The full run contains 72 calls and interleaves the three counts with nine
workers. Smoke data remains separate.

## Analyze

```bash
python benchmarks/low-resource-panel-luna-cardinality/analyze.py NEW_RUN
```

The primary family is 15−10 and 20−15 sentence chrF++, with a hierarchical
bootstrap over languages and verses and Holm correction across those two
adjacent-count comparisons.

## Completed result

The full run completed on 2026-07-20/21 with 72 usable calls: 24 paired verses
at each count. Every call used exact `openai/gpt-5.6-luna` through Azure, with
reasoning tokens at zero. Mean chrF++ was 34.87 at ten examples, 35.51 at
fifteen, and 38.33 at twenty.

The predeclared adjacent effects were +0.64 `[-1.95, +3.13]` for 15−10 and
+2.82 `[-1.07, +6.62]` for 20−15; neither resolved after Holm adjustment. The
predeclared secondary 20−10 effect was +3.46 `[+0.31, +6.45]`, so the run does
provide positive evidence that twenty helps relative to ten, while remaining
too small to locate the gain reliably between the two five-example steps.

Under the frozen conservative decision rule, retain ten as the economical
default because neither adjacent increase resolved. A quality-first reading of
this development panel favors twenty and merits confirmation on new languages.
Twenty nearly doubled mean prompt tokens versus ten (3,035 vs 1,557), while its
24 calls cost only $0.0234 more in this run. The complete run cost $0.1958, with
no failed or unusable outputs and 12 locally repaired wrapper omissions.

The smoke and immutable full evidence are under
[`benchmark_results/low-resource-panel-luna-cardinality`](../../benchmark_results/low-resource-panel-luna-cardinality).
