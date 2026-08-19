# Benchmark data

Frozen extracts and model traces that are not themselves paired experiments.
Question-specific benchmarks still live under `benchmarks/`. Language samples
still live under `panels/`.

- [`low-resource-traces-v1`](low-resource-traces-v1): gold plus 10-shot Luna
  drafts for three sparse NT-complete languages, with a random slice of other
  gold cells hidden from retrieval.
- [`gold-corruption-v1`](gold-corruption-v1): labeled gold-target corruptions
  across the 18-language NT-complete panel. No model calls.
