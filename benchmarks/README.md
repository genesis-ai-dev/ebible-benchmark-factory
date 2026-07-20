# Default benchmark patterns

These benchmarks are starting points, not universal claims about every language
or model. Copy one with `ebiblebench new`, edit its research contract and arms,
then validate it before making model calls.

- `prompt-ab`: change one instruction while holding examples and targets fixed.
- `context-vs-retrieval`: compare more retrieved examples with fewer retrieved
  examples plus immediate gold passage context.
- `retrieval-strategies`: compare branching BM25, plain BM25, and a deterministic
  random negative control using identical passages and prompt structure.
- `context-corrigibility`: measure how future translation changes as a fixed
  bank of unverified draft examples is progressively corrected to gold.
- `context-cardinality`: measure the quality and prompt-cost curve for nested
  sets of 0 through 50 retrieved examples whose source and target are all gold.

All corpus paths use `EBIBLE_CORPUS_DIR`; no corpus or API credential is bundled.
