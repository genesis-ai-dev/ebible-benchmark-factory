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
