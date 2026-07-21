# Luna Usarufa corpus-induced grammar guide

This lean ten-call extension adds one reusable conservative Usarufa structure
guide to the exact stored 20-example prompts from the fresh coverage-gap run.
The guide was induced once from 80 approved pairs, then pruned during preflight
to remove false or overstated grammatical claims. It contains no query-specific
content-word lexicon.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/luna-usarufa-grammar-guide
python -m ebiblebench.cli run benchmarks/luna-usarufa-grammar-guide \
  --results-root benchmark_results --yes
```

Because the OpenRouter weekly limit prevented another paired baseline, this is
a directional screen against the exact stored parent baseline. Any positive
result must be repeated contemporaneously.
