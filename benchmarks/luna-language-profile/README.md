# GPT-5.6 Luna language capability profile

This benchmark gives Luna a compact but broad language stress test: 20
languages spanning sparse, moderate, and broad written-resource proxies, with
five identical held-out source verses and 20 approved gold examples per call.
It is designed to answer two practical questions without a giant run:

1. Does Luna show operational or script failures on particular languages?
2. How does reference agreement vary across languages and resource tiers?

The full profile is 100 calls. It uses 12 parallel workers. The three-call
smoke deliberately covers sparse/moderate/broad tiers and Syriac, Bengali, and
Japanese scripts on one shared source.

## Prepare and validate

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python benchmarks/luna-language-profile/prepare_data.py
python -m ebiblebench.cli validate benchmarks/luna-language-profile
python benchmarks/luna-language-profile/audit_design.py
```

`prepare_data.py` is deterministic. Do not regenerate the frozen data after
looking at results.

## Run

```bash
python -m ebiblebench.cli run benchmarks/luna-language-profile --smoke 3 --yes
python -m ebiblebench.cli run benchmarks/luna-language-profile --yes
```

The exact requested model is `openai/gpt-5.6-luna`, reasoning is disabled, and
temperature is omitted. Smoke and full runs are stored separately.

## Analyze

```bash
python benchmarks/luna-language-profile/analyze.py \
  benchmark_results/luna-language-profile/FULL_RUN_DIRECTORY
```

The custom analysis writes `profile-analysis.json` and `profile-report.md`
beside the generic immutable run artifacts. It reports blocked-bootstrap
overall and tier estimates, five-verse per-language profiles, execution and
script diagnostics, and predeclared operational and quality-watch flags.

Read [`research.md`](research.md) for the complete frozen design, resource
proxy, inference, cost gate, and claim boundary.
