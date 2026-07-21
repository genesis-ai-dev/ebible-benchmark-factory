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

## Completed directional result

All ten guide calls succeeded for $0.022972. Against the exact stored parent
baseline, the guide improved mean sentence chrF++ from 27.96 to 29.74 (+1.78,
conditional paired bootstrap interval `[+0.23, +3.36]`) and improved 8 of 10
verses. It added 487 prompt tokens on average. This is promising but not yet a
production result because the baseline was not contemporaneously regenerated.
