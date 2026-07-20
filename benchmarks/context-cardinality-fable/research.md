# Research contract: Fable gold context cardinality

## Decision

How many globally retrieved, approved examples should an isolated-verse prompt
use with Claude Fable 5 at its lowest supported reasoning effort?

## Preregistered design

This is an intentionally half-size, exploratory model replication of
`context-cardinality`. It uses the same gold-only prompt, nine counts (0, 1, 2,
5, 10, 15, 20, 30, 50), approved pool, retrieval prefixes, and
English-to-Swahili corpus. The 25 targets are the first 25 units in the original
randomized 150-unit Qwen manifest order. The rule is independent of individual
model outcomes, and the exact indices and source-manifest hash are preserved in
`data/`.

The primary estimand is Fable `gold_10` minus `gold_00` paired mean sentence
chrF++. A one-point effect is practically meaningful. Counts versus zero,
adjacent increments, and smaller counts versus 50 follow the original analysis.
Absolute Fable-versus-Sonnet-versus-Qwen comparisons use the same 25 units and
identical prompt hashes but are secondary because generations occurred at
different times.

OpenRouter receives the exact model `anthropic/claude-fable-5`, rather than the
moving `latest` alias. A zero-reasoning smoke was attempted first, but the API
rejected it before billing because Fable requires reasoning. The catalog lists
`low` as its minimum supported effort, so the executable design uses explicit
`reasoning.effort: low`. The original 120-token Sonnet cap proved too short for
Fable and an early full-run attempt was stopped. A diagnostic on the longest
source verse completed normally in 140 tokens, so the final frozen cap is 256.

## Cost control

The full 25-unit run requires 225 calls, plus a separate 45-call smoke. Before
the first call, Sonnet token counts implied $4.29 for the full run and $0.81 for
the smoke. The successful Fable smoke showed about 32% more prompt tokens and
cost $1.087, just below the $1.10 stop threshold. The revised expected cost for
the final full run is about $5.65; the conservative 256-output-token ceiling is
$7.60 before retries. Stop and review if the actual model differs or reasoning
overhead, truncations, failures, or projected full-run cost exceed those bounds.

## Scope and disclaimer

The user deliberately requested half of the preceding full run to control cost.
At n=25, this study is underpowered for small adjacent differences and should be
treated as an exploratory curve, not a precise optimum or universal model
ranking. Any graph must label Fable's small sample and either compare every
model on these exact 25 verses or clearly disclose unmatched sample sizes.

## Execution log

- Reasoning-off smoke ID: `20260720T194957Z-context-cardinality-fable-aa8f613d`.
  All 45 requests were rejected before generation or billing because Fable makes
  reasoning mandatory.
- Successful low-effort smoke ID:
  `20260720T195452Z-context-cardinality-fable-a4678921`. All 45 calls returned
  the exact model through Google, stopped normally, and met the XML contract.
  Two rows reported 21 reasoning tokens in total. Reported cost was $1.0874.
- Two one-call cap diagnostics cost $0.1472 combined. The diagnostic on the
  longest 48-word source stopped normally at 140 completion tokens.
- The first full-run attempt,
  `20260720T195657Z-context-cardinality-fable-0efec093`, was manually stopped at
  48 checkpointed rows after five verses exhausted the inherited 120-token cap.
  Those five rows had each been retried four times; reported cost across the
  partial attempt was $1.8465. This attempt is invalid and will not be pooled.
- The corrected 256-token attempt,
  `20260720T200146Z-context-cardinality-fable-a9fbe0c7`, was manually stopped at
  24 checkpointed rows when the API key reached its $10 weekly limit. Fifteen
  rows succeeded, nine were unbilled 403 rejections, and reported cost was
  $0.4196. This attempt is also invalid and will not be pooled.
- The weekly limit was raised and a new clean run completed on 2026-07-20. Full
  run ID: `20260720T203405Z-context-cardinality-fable-a9fbe0c7`.
- All 225 calls returned `anthropic/claude-fable-5`, stopped normally, and met
  the XML contract without repair. Providers were Google 218 and Anthropic 7;
  every row succeeded on its first attempt.
- The clean run used 471,552 prompt tokens, 19,406 completion tokens, and 132
  reported reasoning tokens. Its cost was $5.6858. Total Fable research spend,
  including the smoke, diagnostics, and excluded attempts, was $9.1866.

## Result and product decision

The planned 10-versus-zero contrast is **unresolved**, not negative. Ten gold
examples increased mean chrF++ by +3.06, but the 95% bootstrap interval was
`[-1.44, +7.26]`, n=25. The observed 80%-power MDE was 6.34 points, confirming
that this intentionally small run could not reliably resolve an effect of the
observed size. Ten examples did reduce capped word edits by 1.52
`[-2.80, -0.32]`, a favorable secondary signal for human review effort.

| Gold examples | Mean chrF++ | Effect versus zero (95% CI) | Mean prompt tokens |
|---:|---:|---:|---:|
| 0 | 57.82 | reference | 182 |
| 1 | 60.00 | +2.18 `[-1.70, +5.79]` | 323 |
| 2 | 61.49 | +3.67 `[+0.39, +7.09]` | 457 |
| 5 | 60.17 | +2.35 `[-1.99, +6.60]` | 851 |
| 10 | 60.88 | +3.06 `[-1.44, +7.26]` | 1,425 |
| 15 | 61.50 | +3.68 `[-1.05, +8.42]` | 2,052 |
| 20 | 61.27 | +3.45 `[-0.80, +7.24]` | 2,672 |
| 30 | 61.88 | +4.06 `[-0.27, +7.87]` | 4,059 |
| 50 | 62.62 | +4.80 `[+2.04, +7.65]` | 6,842 |

Only the 50-example arm retained a clear chrF++ benefit after the planned Holm
adjustment (adjusted p=0.0056). No adjacent increment was resolved, and the
non-monotonic means at 2, 5, 15, and 20 examples are compatible with ordinary
sampling and API variation. Nor did any smaller arm meet the predeclared
one-point non-inferiority rule against 50: even 30 minus 50 had CI
`[-3.63, +1.57]`. This run therefore cannot locate a plateau or optimal count.

The primary estimate was similar after provider adjustment (+2.74
`[-1.90, +7.03]`) and on 22 same-provider pairs (+2.57
`[-2.44, +7.25]`). With no failed or truncated rows, intent-to-treat,
complete-case, and normal-stop estimates were identical.

On the exact 25-verse matched subset, Fable scored 2.70 points above Sonnet at
10 examples `[+0.02, +5.52]`, but this cross-time, multi-count comparison is
post-hoc and not multiplicity-adjusted. More importantly for prompting, the
Fable zero-to-ten gain differed from Sonnet by only -0.36 points
`[-5.59, +4.29]`; the small run cannot establish different context
responsiveness between those models.

### Decision

Do **not** claim a Fable-specific optimum from this half-size benchmark. Retain
10 gold examples as the provisional cost-conscious operational default because
it uses 21% of the 50-example prompt tokens and is consistent with the broader
Qwen and Sonnet evidence—not because this Fable run proved it optimal. Fifty
was the highest observed Fable mean and clearly outperformed zero, but its
advantage over ten was +1.74 with CI `[-0.87, +4.89]`, so that quality-cost
tradeoff remains unresolved. A precise Fable decision would require a larger
paired replication; this result should remain visibly labeled exploratory.
