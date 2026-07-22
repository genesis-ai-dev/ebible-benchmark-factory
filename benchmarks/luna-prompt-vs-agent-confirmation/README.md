# Luna prompted versus Luna agent confirmation

Fresh 12-language, 36-translation comparison of raw GPT-5.6 Luna with the full-
corpus top ten versus the same model in the mandatory explore-first Codex
workflow. Eight languages are in the frozen sparse written-resource tier, two
are moderate, and two are broad.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src

python3 benchmarks/luna-prompt-vs-agent-confirmation/audit_design.py

python3 benchmarks/luna-prompt-vs-agent-confirmation/run_raw.py \
  --smoke-language aii --env-file /path/to/.env --yes
python3 benchmarks/luna-prompt-vs-agent-confirmation/run_agent.py \
  --smoke-language aii --yes

python3 benchmarks/luna-prompt-vs-agent-confirmation/run_raw.py \
  --env-file /path/to/.env --yes
python3 benchmarks/luna-prompt-vs-agent-confirmation/run_agent.py --yes

python3 benchmarks/luna-prompt-vs-agent-confirmation/audit_run.py \
  <raw-run> <agent-run>
python3 benchmarks/luna-prompt-vs-agent-confirmation/analyze.py \
  <raw-run> <agent-run>
```

See [`research.md`](research.md) for the preregistered claim boundary and
[`result.md`](result.md) for the completed result.
