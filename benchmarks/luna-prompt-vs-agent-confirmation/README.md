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

## Preloaded-baseline follow-up

The prospective follow-up gives the agent all three exact raw comparator
top-ten blocks directly in its launch prompt, then requires it to use the full
project to go beyond that baseline. It reuses the completed raw run.

```bash
python3 benchmarks/luna-prompt-vs-agent-confirmation/audit_preloaded_design.py
python3 benchmarks/luna-prompt-vs-agent-confirmation/run_agent.py \
  --preload-baseline --smoke-language aii --yes
python3 benchmarks/luna-prompt-vs-agent-confirmation/run_agent.py \
  --preload-baseline --yes
```

The frozen delta is documented in
[`preloaded_followup.yaml`](preloaded_followup.yaml).

The initial full follow-up exposed prompt-recency noncompliance in three of
twelve sessions. The enforced revision appends the exploration requirement
after all example blocks and permits one treatment-integrity retry:

```bash
python3 benchmarks/luna-prompt-vs-agent-confirmation/run_agent.py \
  --preload-baseline --require-exploration-compliance --yes
```

Its prospective delta and validity rule are frozen in
[`preloaded_enforced_followup.yaml`](preloaded_enforced_followup.yaml).

After that revision still failed the smoke by answering directly, the final
prompt construction separates the exact example pairs from the deferred source
queries and makes the three corpus commands the mandatory first phase. See
[`preloaded_phase_separated_followup.yaml`](preloaded_phase_separated_followup.yaml).

Because the final translation schema itself continued to cue immediate answers,
the accepted harness design uses a same-session two-turn workflow: research and
evidence first, then resume that exact Codex session for structured translation.

```bash
python3 benchmarks/luna-prompt-vs-agent-confirmation/run_agent.py \
  --preload-baseline --require-exploration-compliance --staged-research --yes
```

See [`preloaded_staged_followup.yaml`](preloaded_staged_followup.yaml).
The completed result is in
[`preloaded_staged_result.md`](preloaded_staged_result.md).

## Terra model-by-harness extension

The prospective Terra extension holds the staged panel, ordered top-ten
examples, prompts, tools, evidence gate, metrics, and analysis constant while
changing both arms to GPT-5.6 Terra with reasoning disabled. It estimates both
Terra's within-model agent gain and the difference in agent gains between Terra
and Luna. Because it reuses the same panel, it is a model extension rather than
an independent replication.

```bash
python3 benchmarks/luna-prompt-vs-agent-confirmation/run_raw.py \
  --model openai/gpt-5.6-terra --arm-key prompted_terra \
  --env-file /path/to/.env --yes
python3 benchmarks/luna-prompt-vs-agent-confirmation/run_agent.py \
  --model gpt-5.6-terra --arm-key agent_terra \
  --preload-baseline --require-exploration-compliance \
  --staged-research --yes
```

The frozen extension is documented in
[`terra_staged_extension.yaml`](terra_staged_extension.yaml).
The completed result is in
[`terra_staged_result.md`](terra_staged_result.md).
