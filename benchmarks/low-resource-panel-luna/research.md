# Research contract: exact GPT-5.6 Luna extension

## Decision

Determine whether GPT-5.6 Luna should replace GPT-5.6 Terra as the economical
model advanced to an independent low-resource confirmation panel, or Claude
Fable 5 as the quality incumbent.

This is a frozen extension of the same eight-language panel. It reuses the exact
24 held-out verse assignments, 600 approved-example indices, branching
retrieval outputs, prompts, references, completion caps, and metrics. Existing
runs remain immutable.

## Exact model

OpenRouter's public catalog was checked on 2026-07-21. The only model arm is
`openai/gpt-5.6-luna`, canonical slug
`openai/gpt-5.6-luna-20260709`, priced at $1/M input and $6/M output. The model
supports `reasoning_effort: none`; reasoning is explicitly disabled. Luna does
not advertise temperature support, so the optional temperature field is
omitted exactly as it was for Terra.

## Allocation

- 8 languages × 3 independent ten-example verses = 24 primary calls;
- the first verse per language also at zero and three examples = 16 calls;
- 40 Luna calls total, plus a separate three-call Assyrian smoke;
- eight randomized concurrent workers for the complete run.

Failed or truncated calls remain zero-quality outputs in intent-to-treat
analysis. The three-example prompt is the exact prefix of the ten-example
retrieval.

## Inference frozen before calls

Sentence chrF++ is primary. Every language contributes equally, with a
hierarchical paired bootstrap over languages and then verses.

Two separate decisions are predeclared at ten examples:

1. **Quality incumbent:** Luna replaces Fable only if the 95% interval for
   Luna minus Fable is entirely above zero.
2. **Economical candidate:** because Luna's catalog prices are 60% below
   Terra's, Luna advances over Terra only if the 95% interval for Luna minus
   Terra is entirely above −2 chrF. This is a conservative screening
   noninferiority rule, not a definitive regulatory-style test.

The matched Luna 3−0, 10−3, and 10−0 anchor effects are secondary directional
screens. Cost, failures, expected-script compliance, providers, and all seven
model ten-example means are descriptive.

## Cost gate

Terra's observed token profile repriced at Luna's catalog rates predicts about
$0.08 for all 40 calls and roughly $0.01 for smoke. Stop after smoke if the
actual model ID differs, reasoning is not disabled, ordinary translations hit
the completion cap, or the projected full cost exceeds $0.20.

## Claim boundary

Luna calls occur after the stored comparators, so provider and temporal drift
are not controlled contemporaneously. This same-language extension is a
screen, not independent confirmation. Any production replacement still needs
Fable, Terra, and Luna run together on newly selected languages.

## Status

Completed. The design was frozen in commit `fc83c9e` before any Luna API calls.

## Execution record

Offline validation produced 40 trials across 40 frozen condition units and one
new model arm; the leakage and nesting audit passed with no warnings. All 22
repository tests passed.

The separate three-call Assyrian smoke returned exact
`openai/gpt-5.6-luna` responses from Azure with reasoning tokens at zero, no
failures, and $0.0094 reported cost. The 40-call run then completed with eight
workers in under a minute for $0.0687. All 40 actual model IDs matched, every
response was usable, and all expected non-Latin scripts were present at ten
examples. One complete, properly tagged Vwanji translation had a
`content_filter` finish reason and was retained normally rather than treated as
a failure. Four other ten-example responses omitted only the requested wrapper
tag; the stored parser repaired these locally without an additional API call.

The immutable evidence is stored at:

- `benchmark_results/low-resource-panel-luna/smoke-20260721T030738Z-266a57f7`
- `benchmark_results/low-resource-panel-luna/20260721T030758Z-d4408a86`

The combined analyzer passed strict identity checks for all 40 Luna condition
units and prompt hashes, 600 approved indices, 24 evaluation units, selection
hashes, source hash, and eight target hashes.

## Result

At ten examples, Luna averaged 35.75 chrF++ across the eight languages. That
placed it second numerically: Fable 38.10, Luna 35.75, Terra 35.53, Opus 35.35,
Kimi 33.01, Sonnet 29.55, and Qwen 18.79.

The predeclared screens were:

| Screen | Effect (95% CI) | Rule | Result |
|---|---:|---|---|
| Luna − Fable | −2.35 `[-9.81, +5.36]` | lower bound > 0 | not passed |
| Luna − Terra | +0.22 `[-2.87, +3.57]` | lower bound > −2 | not passed |

Luna therefore does not replace Fable as the quality incumbent. It also cannot
yet replace Terra under the strict economical-candidate rule: the observed
quality was effectively level, but the interval allowed Luna to be 2.87 points
worse, narrowly outside the frozen 2-point margin. Retain Terra for the planned
confirmation while treating Luna as a highly promising unresolved alternative.

A post-hoc sensitivity excluded the four wrapper-repaired Luna units and their
paired comparator rows. Luna minus Terra remained essentially zero at +0.07
`[-3.23, +3.58]`, and Luna minus Fable was +0.82 `[-8.85, +11.98]`. The primary
intent-to-treat result remains the decision basis; format repair does not
explain away the unresolved comparison.

Luna's 24 ten-example calls cost $0.0519, about 65% less than Terra's stored
$0.1475 and 93% less than Fable's $0.7426. All three had different call times,
and Luna and Terra were routed to different providers, so these exact-prompt
cost and quality comparisons remain noncontemporaneous.

Luna's matched anchor rose from 14.76 at zero examples to 29.38 at three and
34.60 at ten. The 10−3 effect was +5.22 `[+1.08, +9.29]`, reinforcing the
model-specific finding that Luna benefits from ten examples even though Fable
had been flat after three.

The next decision-grade experiment should run Fable, Terra, and Luna together
on a newly selected language panel. It should retain the −2 chrF Luna-versus-
Terra margin and allocate enough languages to narrow the current `[-2.87,
+3.57]` interval.
