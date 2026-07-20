# Research contract: retrieval strategies

## Estimands

Paired mean sentence chrF++ for plain BM25 minus branching BM25, and deterministic
random retrieval minus branching BM25. Apply Holm correction across the two
primary comparisons.

## Controls

Use identical targets, approved pools, example counts, local context, model
settings, and prompt labels. Only the retrieved example identities may differ.

## Required diagnostics

Report unique query-token coverage, IDF-weighted coverage, provider sensitivity,
and the number of prompts whose retrieved sets actually changed. Treat random
retrieval as a negative control, not a plausible production candidate.
