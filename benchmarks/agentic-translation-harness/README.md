# Agentic translation harness

This benchmark gives one Codex session an entire three-verse translation
project. It compares a static batch containing the exact ten examples from the
stored raw Luna prompts with a searchable full-project arm whose held-out target
lines are redacted.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src

python3 benchmarks/agentic-translation-harness/audit_design.py
python3 benchmarks/agentic-translation-harness/run_codex.py --smoke-language aii --yes
python3 benchmarks/agentic-translation-harness/analyze.py benchmark_results/agentic-translation-harness/<run-id>
```

After a valid smoke, omit `--smoke-language` to run all eight language projects.
The runner defaults to four concurrent Codex sessions. Each language-arm pair is
one session and produces all three translations together.

See [`research.md`](research.md) for the frozen contrasts, leakage boundary, and
claim limits. The completed Luna/Codex experiment, including its two preserved
primary failures, one-time diagnostic reruns, and raw Luna retrieval replay, is
summarized in
[`result.md`](result.md).

The replay control can be reproduced separately:

```bash
python3 benchmarks/agentic-translation-harness/run_retrieval_replay.py \
  --env-file /path/to/.env --yes
python3 benchmarks/agentic-translation-harness/analyze_replay.py \
  <primary-run> <diagnostic-run> <replay-run>
```
