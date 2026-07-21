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
