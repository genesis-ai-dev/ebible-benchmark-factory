# Fable gold context-cardinality results

This directory preserves the exploratory 25-unit Claude Fable 5 replication of
the all-gold retrieved-example count curve.

- `20260720T203405Z-a9fbe0c7/` is the clean 25-unit, nine-arm full run. It
  contains the frozen manifest, all prompts and raw responses, generated
  summary/report, preregistered cardinality analysis, and exact matched
  comparison with stored Sonnet and Qwen rows.
- `smoke-20260720T195452Z-a4678921/` is the successful five-unit low-reasoning
  smoke and is not pooled into the result.
- `failed-smoke-reasoning-off-20260720T194957Z-aa8f613d/` records the unbilled
  discovery that Fable does not permit reasoning to be disabled.
- `aborted-cap-20260720T195657Z-0efec093/` and
  `aborted-key-limit-20260720T200146Z-a9fbe0c7/` preserve stopped execution
  attempts. Neither is pooled into the clean result.

The durable interpretation and product decision are in
[`benchmarks/context-cardinality-fable/research.md`](../../benchmarks/context-cardinality-fable/research.md).
No API credential is stored in these artifacts. The local mutable result index
is deliberately excluded from version control.
