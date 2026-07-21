# Luna Usarufa coverage-gated aids

This fresh twenty-call confirmation tests a source-only policy discovered on
the five development verses: add semantic and alignment aids only when at
least one content word is absent from the 20 retrieved English example sides.
The semantic scaffold clarifies the uncovered concept; the verse-level gate
also permits high-confidence companion-term concordances, always using complete
attested target words inside a full approved parallel row. Candidate forms must
also pass an independent bidirectional eflomal Bayesian-HMM agreement filter.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/luna-usarufa-coverage-gated-aids
python -m ebiblebench.cli run benchmarks/luna-usarufa-coverage-gated-aids \
  --results-root benchmark_results --yes
```

See [`research.md`](research.md) for selection rules and the success criterion.
