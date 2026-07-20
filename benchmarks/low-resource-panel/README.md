# Budgeted low-resource multilingual model screen

This benchmark compares Claude Fable 5, Claude Sonnet 4.6, and Qwen 3.5 9B
across eight underrepresented target languages. It uses 120 analyzed calls and
never provides more than ten retrieved approved examples. The frozen screen was
completed on 2026-07-20.

The full scientific contract and limitations are in
[`research.md`](research.md). Exact configuration is in [`plan.yaml`](plan.yaml).

## Result

![Model quality at ten examples and matched zero-, three-, and ten-example curves across eight low-resource languages](../../docs/low-resource-panel.svg)

At ten examples, equal-language macro chrF++ was 38.10 for Fable, 29.55 for
Sonnet, and 18.79 for Qwen. Fable led Sonnet by +8.54
`[+2.94, +15.02]` chrF++ and Qwen by +19.30 `[+6.23, +33.66]`; both survived
the predeclared Holm correction. The successful-output sensitivity preserved
the same ordering.

On the matched 0/3/10 anchor, Fable improved from zero to three examples by
+8.80 `[+1.09, +15.52]`, while ten versus three was −0.17
`[−10.83, +9.20]`. Three examples are therefore the best-supported economical
Fable setting in this screen, but the run does not establish equivalence or a
true optimum. The curve was model-dependent: Sonnet alone resolved ten above
three.

The full generated report and raw trials are preserved in
[`benchmark_results/low-resource-panel/20260720T213551Z-5d4f3fd1`](../../benchmark_results/low-resource-panel/20260720T213551Z-5d4f3fd1).

## Validate the frozen design

Point `EBIBLE_CORPUS_DIR` at a downloaded eBible corpus, then run:

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/low-resource-panel
python benchmarks/low-resource-panel/audit_design.py
```

The expected audit is eight languages and families, four scripts, 24
independent language–verse units, 40 paired model-condition units, and 120
trials. It also checks retrieval nesting, model-invariant prompts, per-model
reasoning settings, and evaluation leakage.

## Run

To repeat the benchmark, first run the Assyrian anchor through all three counts
and models (nine calls):

```bash
python -m ebiblebench.cli run benchmarks/low-resource-panel --smoke 3 --yes
```

Review actual models, Fable's reasoning setting, failures, truncations, script
compliance, and projected full-run cost. Stop for review if the projection
exceeds $2.00. Then, with explicit approval, run the frozen 120-call screen:

The first operational smoke established that non-Latin targets need a 768-token
ceiling because subword tokenization can be much denser; Latin targets retain a
256-token ceiling. Both smoke runs are excluded from all quality estimates.

```bash
python -m ebiblebench.cli run benchmarks/low-resource-panel --yes
```

## Analyze

```bash
python benchmarks/low-resource-panel/analyze.py \
  benchmark_results/low-resource-panel/20260720T213551Z-5d4f3fd1
```

The primary comparison uses three ten-example verses per language. A matched
anchor verse per language estimates the directional zero-, three-, and
ten-example curve. The analysis writes `panel-analysis.json` and
`panel-report.md` into the run directory.
