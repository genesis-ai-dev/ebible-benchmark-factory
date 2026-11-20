# Benchmark data

Frozen extracts and model traces that are not themselves paired experiments.
Question-specific benchmarks still live under `benchmarks/`. Language samples
still live under `panels/`.

- [`luna-sparse-panel-bon-v1`](luna-sparse-panel-bon-v1): eight independent
  Luna drafts per sparse-panel verse. Selector playground; do not regenerate.
- [`low-resource-traces-v1`](low-resource-traces-v1): gold plus 10-shot Luna
  drafts for three sparse NT-complete languages, with a random slice of other
  gold cells hidden from retrieval.
- [`gold-corruption-v1`](gold-corruption-v1): labeled gold-target corruptions
  across the 18-language NT-complete panel. No model calls.
- [`gold-corruption-confirm-v1`](gold-corruption-confirm-v1): the same
  operators on 19 unused languages and a new 40-verse NT sample. Used to
  score the frozen L0003 detector, not to retrain it.
- [`gold-corruption-jev-anomaly-v1`](gold-corruption-jev-anomaly-v1):
  128-unit confirm-v1 slice for gold-blind Jev wreck detection. Do not
  regenerate.
- [`jev-screens-v1`](jev-screens-v1): four gold-blind Jev identity slices
  (wrong language, example gate, paraphrase, name presence). Do not
  regenerate.
- [`gold-corruption-v3`](gold-corruption-v3): all 37 languages, new 80-verse
  sample. Practice decides keep for the next search.
