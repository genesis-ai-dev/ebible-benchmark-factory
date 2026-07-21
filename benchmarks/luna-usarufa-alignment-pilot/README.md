# Luna Usarufa alignment pilot

This paired ten-call pilot compares the exact stored 20-example Usarufa prompt
against that prompt plus conservative correspondences learned locally through
a hybrid of IBM Model 1 and contextual subword association.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/luna-usarufa-alignment-pilot
python -m ebiblebench.cli run benchmarks/luna-usarufa-alignment-pilot \
  --results-root benchmark_results --yes
```

Read [`research.md`](research.md) for the frozen pilot contract and claim
boundary.
