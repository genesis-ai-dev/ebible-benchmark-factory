# Gold context-cardinality results

This directory preserves the first executed all-gold retrieved-example count
curve produced by the factory.

- `20260720T182305Z-fe801c06/` is the preregistered 150-unit, nine-arm run. It
  contains the frozen manifest, every prompt and raw response, generated
  summary/report, and the planned cardinality and operational analysis.
- `smoke-20260720T182032Z-48a8b1d8/` is the separate five-unit execution check.
  It is retained for operational provenance and is not pooled into the result.

The durable interpretation and product decision are in
[`benchmarks/context-cardinality/research.md`](../../benchmarks/context-cardinality/research.md).
No API credential is stored in these artifacts. The local mutable result index
is deliberately excluded from version control.
