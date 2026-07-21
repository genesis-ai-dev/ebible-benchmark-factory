# Luna Usarufa grammar-guide confirmation

This is the contemporaneous paired confirmation of the frozen conservative
grammar-guide screen. It makes 20 randomized Luna calls: ten exact baseline
prompts and the same ten prompts with only the fixed guide inserted.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate \
  benchmarks/luna-usarufa-grammar-guide-confirmation
python benchmarks/luna-usarufa-grammar-guide-confirmation/audit_design.py
python -m ebiblebench.cli run \
  benchmarks/luna-usarufa-grammar-guide-confirmation \
  --results-root benchmark_results --workers 20 --provider-sort throughput --yes
```

The design, guide hash, parent prompt hash, model settings, decision rule, and
cost ceiling are frozen before calls. See `research.md` for the contract.
