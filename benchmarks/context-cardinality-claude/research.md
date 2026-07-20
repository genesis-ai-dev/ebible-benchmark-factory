# Research contract: Claude gold context cardinality

## Decision

How many globally retrieved, approved examples should the default isolated-
verse prompt use with Claude Sonnet 4.6 when extended reasoning is disabled?

## Preregistered design

This is a cost-capped model replication of `context-cardinality`. It uses the
same gold-only prompt, counts (0, 1, 2, 5, 10, 15, 20, 30, 50), approved pool,
retrieval prefixes, and English-to-Swahili corpus. The 50 targets are the first
50 units in the original randomized 150-unit manifest order. The selection rule
was frozen without consulting stored Qwen outcomes, and exact indices and the
source-manifest hash are preserved in `data/`.

The primary estimand is Claude `gold_10` minus Claude `gold_00` paired mean
sentence chrF++. A one-point effect is practically meaningful. Counts versus
zero, adjacent increments, and smaller counts versus 50 follow the original
analysis. Absolute Claude-versus-Qwen differences use the same 50 units and
identical prompt hashes but are secondary because generations occurred at
different times.

OpenRouter receives model `anthropic/claude-sonnet-4.6` and explicit reasoning
configuration `enabled: false`. The runner records reported reasoning tokens;
any nonzero smoke value blocks the full run pending review. Maximum completion
length is reduced to 120 tokens because the prior outputs averaged about 50 and
the prompt requests one verse under 100 words.

## Cost control

The 50-unit run requires 450 calls, plus a separate 45-call smoke. The matched
Qwen rows used 677,679 prompt and 23,798 completion tokens. At the frozen live
OpenRouter list price of $3/M input and $15/M output, expected total Claude cost
is approximately $2.60 including smoke. Stop and review if smoke cost exceeds
$0.40, the actual model differs, reasoning tokens are nonzero, or failures make
the run unsuitable.

## Scope

The reduced sample is designed to detect a large cardinality gain economically,
not to resolve every small adjacent increment. It is a model replication on
previously evaluated targets, not a disjoint language confirmation and not a
general ranking of Claude versus Qwen.

## Execution log

- Date: 2026-07-20
- Full run ID: `20260720T190952Z-context-cardinality-claude-cd3631ce`
- Smoke run ID: `20260720T190727Z-context-cardinality-claude-ad9578dd`
- Model requested and returned for all rows:
  `anthropic/claude-sonnet-4.6`
- Reasoning: explicitly disabled; OpenRouter reported zero reasoning tokens on
  all 45 smoke rows and all 450 full-run rows
- Providers across the 450 retained full-run rows: Amazon Bedrock 360,
  Anthropic 90
- Sample: 50 paired held-out English-to-Swahili verses, nine calls per verse
- Prompt audit: all 450 prompt hashes exactly matched the corresponding stored
  Qwen prompts; retrieval was nested and all 6,650 included targets matched the
  gold corpus
- Output handling: all 450 responses completed normally and met the XML output
  contract; there were no repairs, failures, retries, or truncations
- Usage: 725,518 prompt tokens and 29,026 completion tokens in the full run;
  reported cost was $2.6119. The separate smoke cost $0.2625, making total
  experimental spend $2.8745.

## Result and product decision

Gold examples helped Claude, but substantially less than they helped the smaller
Qwen model on these same targets. The preregistered `gold_10` minus `gold_00`
effect was **+2.50 chrF++**, 95% bootstrap CI `[+0.73, +4.33]`, n=50,
p=0.005. This establishes a positive benefit, but its lower confidence bound is
below the preregistered one-point practical threshold, so this economical run
does not establish with 95% confidence that the benefit exceeds one point.

| Gold examples | Mean chrF++ | Effect versus zero (95% CI) | Mean prompt tokens |
|---:|---:|---:|---:|
| 0 | 56.75 | reference | 133 |
| 1 | 56.93 | +0.18 `[-1.40, +1.76]` | 248 |
| 2 | 57.98 | +1.23 `[-0.58, +3.26]` | 363 |
| 5 | 58.81 | +2.06 `[+0.25, +3.93]` | 671 |
| 10 | 59.25 | +2.50 `[+0.73, +4.33]` | 1,120 |
| 15 | 59.98 | +3.23 `[+1.30, +5.23]` | 1,594 |
| 20 | 60.39 | +3.64 `[+1.66, +5.70]` | 2,075 |
| 30 | 60.74 | +3.99 `[+2.13, +5.92]` | 3,107 |
| 50 | 60.66 | +3.91 `[+2.04, +5.93]` | 5,198 |

No individual adjacent increment was resolved in this 50-unit sample. The
combined 10-to-50 gain was +1.41 chrF++, CI `[+0.06, +3.05]`, so 10 is not a
quality plateau for Claude. Against the 50-example arm, 15 and 20 examples did
not meet the preregistered one-point non-inferiority rule. Thirty did: its
paired difference from 50 was +0.08, CI `[-0.61, +0.82]`. This supports 30 as
the smallest tested quality-preserving alternative to 50, not as proof that 30
is superior.

The same-provider sensitivity for 10 versus zero was +2.09
`[-0.02, +4.31]` on 37 pairs and was underpowered; provider adjustment using all
50 pairs was consistent at +2.72 `[+0.85, +4.50]`. With no failed or truncated
rows, intent-to-treat, complete-case, and normal-stop estimates were identical.

On the exact matched 50-verse subset, Qwen gained +8.61 chrF++ from zero to ten,
whereas Claude gained +2.50. The difference in gains was -6.11
`[-9.94, -2.59]`. This is not evidence that examples are harmful to Claude:
Claude's effect was positive, and its no-example baseline was already 17.83
points above Qwen `[+14.27, +21.64]`. Cross-model absolute differences are
secondary because the generations occurred at different times.

### Decision

Keep **10 gold examples as the economical default** when prompt cost and latency
matter: it used 22% of the 50-example prompt tokens and still produced a clear
positive gain. Use **30** when the requirement is to preserve 50-example quality;
it was the first tested count to meet that preregistered rule while using 60% of
the prompt tokens. Do not describe either as a universal optimum: this was an
intentionally small single-language replication, and the uncertainty around
small adjacent differences remains substantial.
