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

## Completed result

The 100-call profile completed with 100 usable, correctly scripted
translations and no reasoning tokens. The equal-language mean was 47.79 chrF++
`[39.62, 56.75]`; sparse, moderate, and broad written-resource proxy means were
34.19, 57.92, and 55.79 respectively. The full run cost $0.272725.

No language triggered the frozen operational-failure or quality-watch rule.
The lowest reference-agreement means were Mandarin Chinese (20.11), Kaiwá
(21.83), Usarufa (23.72), and Martu Wangka (25.21). Mandarin's five outputs
were semantically faithful on manual inspection despite low surface overlap,
which illustrates why five-verse chrF is a screen rather than a definitive
language ranking. Wrapper markup was locally repaired on nine otherwise usable
outputs, concentrated in Martu Wangka and Kaiwá.

The immutable smoke, full evidence, custom analysis, and report are under
[`benchmark_results/luna-language-profile`](../../benchmark_results/luna-language-profile).
