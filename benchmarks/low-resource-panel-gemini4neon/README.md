# Gemini 4 Neon low-resource extension

Adds exactly `google/gemini-4-neon` (catalog slug `google/gemini-4-neon-20261118`, $3/M input, $15/M output) to the frozen eight-language panel with the parent run's 40 prompts, on the fixed harness (2048 reasoning-token headroom) at temperature 0. Reasoning effort `low`: reasoning is mandatory, and low is the lowest effort the catalog lists (`xhigh`, `high`, `medium`, `low`). Copied from [`low-resource-panel-gemini38`](../low-resource-panel-gemini38). The only other change is that `audit_design.py` now checks temperature against the plan instead of requiring it to be omitted, which the temperature-0 harness made stale.

## Status: blocked by the account's data policy (2026-11-19)

The 3-call smoke run was rejected before any call reached the model, and is kept as `smoke-blocked-20261120T004038Z-839ec345`. OpenRouter returned 404 with "ZDR violation (account settings)". The model was released on 2026-11-18, and none of its endpoints (Google AI Studio standard/flex/priority, Vertex global/priority) are eligible under the account's zero-data-retention policy yet. A one-call probe pinned to each tier was rejected the same way. No tokens were billed.

To run the benchmark, either wait until an endpoint qualifies for zero data retention or relax the setting at https://openrouter.ai/settings/privacy. Then:

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/low-resource-panel-gemini4neon
python benchmarks/low-resource-panel-gemini4neon/audit_design.py
python -m ebiblebench.cli run benchmarks/low-resource-panel-gemini4neon --smoke 3 --yes
python -m ebiblebench.cli run benchmarks/low-resource-panel-gemini4neon --yes
```

Estimated cost of the full run is about $0.31: the measured Gemini 3.8 Flash run ($0.077) scaled by the 4× higher price.
