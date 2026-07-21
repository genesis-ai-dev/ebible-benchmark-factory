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

## Completed result

All 15 calls succeeded for $0.026657. Generic review was +1.27 chrF and
structured review +1.32 versus the contemporaneous baseline rerun, but this was
not an actual correction effect: reviewed outputs copied the frozen draft
almost exactly while the fresh baseline rerun happened to score lower. The
review workflow is rejected in this form.
