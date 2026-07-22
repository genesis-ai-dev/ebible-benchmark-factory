# Agentic exploration instruction

This contemporaneous A/B holds GPT-5.6 Luna, Codex CLI, all 24 tasks, the full
masked corpus, BranchingBM25, local tools, permissions, and three-verse sessions
fixed. It changes only whether the agent receives the existing open-ended
instruction or a mandatory explore-before-translating protocol.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src

python3 benchmarks/agentic-exploration-instruction/run_codex.py \
  --smoke-language aii --yes
python3 benchmarks/agentic-exploration-instruction/audit_run.py <smoke-run>

python3 benchmarks/agentic-exploration-instruction/run_codex.py --yes
python3 benchmarks/agentic-exploration-instruction/audit_run.py <full-run>
python3 benchmarks/agentic-exploration-instruction/analyze.py <full-run>
```

See [`research.md`](research.md) for the frozen claim boundary.
