# Result interpretation and handoff

## Read the artifacts

Inspect all four files:

- `manifest.json`: frozen plan, data hashes, selected indices, prompt signature,
  package version, and validation report;
- `trials.jsonl`: one raw, checkpointed result per call;
- `summary.json`: condition means, paired estimates, providers, models, failures,
  token use, and guardrails;
- `report.md`: generated concise report requiring human/agent interpretation.

Confirm that arm counts are complete and paired before discussing quality.

## State the result

Use this order:

1. direct answer to the production decision;
2. arm means and paired primary effect with interval;
3. practical threshold or equivalence conclusion;
4. token/cost and operational failure consequences;
5. sensitivity checks that could overturn the interpretation;
6. scope and next experiment.

Say “unresolved” when the interval contains both practically meaningful benefit
and harm. Say “no measurable difference” only when the study had enough
precision for the intended decision. Say “equivalent” or “non-inferior” only
when tested against a predeclared margin.

## Diagnose without moving the goalposts

Use examples, compliance, provider subsets, and non-truncated subsets to explain
a primary result. Do not silently replace the primary estimand with the most
favorable subgroup. If failures differ by arm, keep intent-to-treat primary and
show a successful-output sensitivity separately.

If metrics disagree, connect each metric to the product decision. chrF++ is the
default primary measure here; editing effort is often the most useful secondary
measure for a human-review workflow. Treat a favorable TER or BLEU movement as
corroboration only when it matches the predeclared direction and quality story.

## Preserve the decision

Append to `research.md`:

- run directory and run ID;
- date, language pair, model, provider policy, and sample size;
- primary estimate and interval;
- decision and practical consequence;
- limitations and confirmation status;
- exact next question, if any.

Do not rewrite the preregistered hypothesis after seeing results. Mark additions
as results or post-hoc analysis.
