# MiniMax M3.1 Flash low-resource extension (blocked)

This benchmark would add `minimax/minimax-m3.1-flash:free` to the frozen
eight-language low-resource panel, reusing the same 40 prompts and decision
screens as [`low-resource-panel-gpt6-luna`](../low-resource-panel-gpt6-luna).

## Status

Frozen but not run. The three-call smoke on 2026-10-20 never reached the
model: OpenRouter returned 404 because the only endpoint for this model is
excluded by the account's zero-data-retention policy. No output exists and no
estimate is reported. The failed smoke is kept locally under ignored `runs/`
and is not a quality result.

To run it, either a ZDR-compliant endpoint must become available or the
account policy must be changed deliberately. Then:

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/low-resource-panel-minimax-m31-flash
python benchmarks/low-resource-panel-minimax-m31-flash/audit_design.py
python -m ebiblebench.cli run benchmarks/low-resource-panel-minimax-m31-flash --smoke 3 --yes
python -m ebiblebench.cli run benchmarks/low-resource-panel-minimax-m31-flash --yes
```
