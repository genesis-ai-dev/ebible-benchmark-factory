# Gata' source-judge confirmation: candidates

This is stage one of an outcome-blind different-language confirmation. It
generates three exact-prompt Luna candidates for ten fresh Gata' verses.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate \
  benchmarks/luna-gata-source-judge-confirmation-candidates
python benchmarks/luna-gata-source-judge-confirmation-candidates/audit_design.py
python -m ebiblebench.cli run \
  benchmarks/luna-gata-source-judge-confirmation-candidates \
  --results-root benchmark_results --workers 20 --provider-sort throughput --yes
```

Do not inspect gold metrics before the stage-two judge prompts are frozen.

All calls returned target text. One output put the translation before an empty
tag pair; its deterministic, gold-blind recovery is frozen in
`data/format_recovery.json` for the judge stage.
