# AGENTS.md

## Purpose

This repository is a benchmark factory for eBible translation research. Keep
the reusable runner stable while making new research questions easy to express.

## Scientific requirements

- Define the production decision, primary estimand, and practical threshold
  before paid calls.
- Pair experimental arms on identical held-out units and shuffle call order.
- Keep evaluation targets out of approved pools, retrieval, transforms, and
  prompt construction.
- Keep smoke, development, and confirmation runs separate.
- Record failures and use intent-to-treat as the primary analysis.
- Preserve actual model/provider, prompts, corpus hashes, and exact selections.
- Do not claim equivalence from a nonsignificant difference.

## Code structure

- Put reusable mechanics in `src/ebiblebench/` with unit tests.
- Put question-specific logic in `benchmarks/<name>/benchmark.py`.
- Put frozen research choices in `plan.yaml` and conclusions in `research.md`.
- Put reusable gold extracts and model traces in `benchmark-data/<name>/`.
- Register every benchmark directory in `benchmarks/registry.yaml` with its
  outcome, then run `python scripts/build_report.py` to refresh the report,
  `docs/data/results.json`, the README leaderboard, and `benchmarks/README.md`.
  Never edit those generated blocks by hand.
- Keep the long-form narrative in `docs/research-log.md`; keep the top-level
  README short enough for a newcomer to read in five minutes.
- Keep the Codex workflow concise in
  `skills/benchmark-ebible-translations/SKILL.md`; put detail in its references.

## Verification

Run:

```bash
python -m unittest discover -s tests -v
python -m ebiblebench --version
ebiblebench validate <benchmark-directory>
```

Do not make paid model calls in tests.
