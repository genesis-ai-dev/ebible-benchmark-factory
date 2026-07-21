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

## Completed result

The ten-call pilot completed with no failures. Alignment hints reduced mean
sentence chrF++ from 27.63 to 25.79 (paired −1.84, 95% interval
`[−4.18, +0.18]`). Manual inspection found that hints recovered important
Revelation terminology but also caused Luna to emit an incomplete aligned stem
as a word. Bare subword hints are therefore rejected; future alignment work
should use alignments only to select or highlight complete attested forms in
full approved examples.
