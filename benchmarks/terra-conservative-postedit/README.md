# Terra conservative post-editing

Exploratory same-panel benchmark of whether GPT-5.6 Terra can improve its exact
frozen top-ten drafts through conservative post-editing, and whether gated
corpus research adds value beyond a no-tools second pass.

The treatment is intentionally draft-aware: preserve the baseline byte-for-byte
unless a concrete source- and corpus-supported defect is found. The agent must
record a keep/revise decision and evidence before the final translation turn.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src

python3 benchmarks/terra-conservative-postedit/audit_design.py

python3 benchmarks/terra-conservative-postedit/run_review.py \
  --smoke-language aii --env-file /path/to/.env --yes
python3 benchmarks/terra-conservative-postedit/run_agent.py \
  --smoke-language aii --workers 1 --yes
```

See [`plan.yaml`](plan.yaml) and [`POSTEDIT_PROTOCOL.md`](POSTEDIT_PROTOCOL.md)
for the frozen design and conservative decision contract.

The completed result is in [`result.md`](result.md): both review arms retained
all 36 drafts byte-for-byte, producing exactly zero quality change.

## Mandatory-revision extension

The follow-up implements the opposite instruction: every draft is guaranteed
imperfect and every output must differ, while preserving correct material and
using the smallest evidence-backed repair.

```bash
python3 benchmarks/terra-conservative-postedit/audit_forced_design.py
python3 benchmarks/terra-conservative-postedit/run_review.py \
  --forced-revision --smoke-language aii --env-file /path/to/.env --yes
python3 benchmarks/terra-conservative-postedit/run_agent.py \
  --forced-revision --smoke-language aii --workers 1 --yes
```

See [`forced_revision_extension.yaml`](forced_revision_extension.yaml). The
score-blind enforcement amendment in
[`forced_revision_enforcement.yaml`](forced_revision_enforcement.yaml) gives a
raw output copied byte-for-byte one corrective continuation; it never retries
based on a quality signal.
After one corrective continuation proved insufficient for two raw trials, the
uniform final policy in
[`forced_revision_enforcement_v2.yaml`](forced_revision_enforcement_v2.yaml)
allows up to four score-blind corrective continuations.

The final raw run still had one exact-copy noncompliance. The frozen
[`forced_analysis_policy.yaml`](forced_analysis_policy.yaml) therefore keeps
that failure visible but scores the assignment effect using the unchanged
provider output rather than the harness's empty failure sentinel.

The completed extension is in [`forced_result.md`](forced_result.md): forced
raw review was -0.50 chrF++ and the forced corpus agent was -0.49 versus the
original drafts, with no detectable agent advantage.
