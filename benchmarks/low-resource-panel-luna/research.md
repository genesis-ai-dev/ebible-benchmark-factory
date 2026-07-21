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

Frozen before any Luna API calls; awaiting offline validation and the separate
three-call smoke.
