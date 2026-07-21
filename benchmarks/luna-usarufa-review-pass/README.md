# Luna Usarufa source-grounded review pilot

This fifteen-call paired pilot compares an exact baseline rerun with two
second-pass workflows over frozen first-pass drafts: generic source review and
review aided by a frozen source-only semantic scaffold.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/luna-usarufa-review-pass
python -m ebiblebench.cli run benchmarks/luna-usarufa-review-pass \
  --results-root benchmark_results --yes
```

Read [`research.md`](research.md) for the frozen contract and claim boundary.
