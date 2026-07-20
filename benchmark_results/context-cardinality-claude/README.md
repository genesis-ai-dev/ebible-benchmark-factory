# Claude gold context-cardinality results

This directory preserves the cost-capped Claude Sonnet 4.6 replication of the
all-gold retrieved-example count curve.

- `20260720T190952Z-cd3631ce/` is the 50-unit, nine-arm full run. It contains
  the frozen manifest, all prompts and raw responses, generated summary/report,
  preregistered cardinality analysis, and matched comparison with stored Qwen
  rows.
- `smoke-20260720T190727Z-ad9578dd/` is the separate five-unit execution check.
  It is retained for operational provenance and is not pooled into the result.

The durable interpretation and product decision are in
[`benchmarks/context-cardinality-claude/research.md`](../../benchmarks/context-cardinality-claude/research.md).
No API credential is stored in these artifacts. The local mutable result index
is deliberately excluded from version control.
