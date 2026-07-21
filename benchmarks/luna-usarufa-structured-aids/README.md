# Luna Usarufa structured-aids pilot

This four-arm paired pilot keeps Luna's exact stored 20-example prompts fixed
and tests two aids that are not ordinary retrieval-count changes:

- a contextual concordance that masks the English focus term, retrieves the
  nearest remaining source context, and exposes only complete Usarufa words in
  their full approved source/translation row;
- a target-free English semantic scaffold that makes propositions and likely
  source senses explicit;
- both aids together.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/luna-usarufa-structured-aids
python -m ebiblebench.cli run benchmarks/luna-usarufa-structured-aids \
  --results-root benchmark_results --yes
```

The five generated scaffolds are frozen in
[`data/semantic_scaffolds.json`](data/semantic_scaffolds.json). Read
[`research.md`](research.md) for the preregistered claim boundary.

## Completed result

All 20 calls succeeded for $0.058906. Mean sentence chrF++ was 27.71 for the
fresh baseline, 27.10 for contextual concordance (−0.61), 28.39 for the
semantic scaffold (+0.69), and 26.49 for both aids (−1.22). The scaffold
improved Matthew, Acts, and Revelation but did not reach the preregistered
threshold. Concordance clearly repaired important Revelation terminology and
helped Acts, but sharply degraded 1 John; copying automatically selected forms
without inflection/role control remains unsafe.
