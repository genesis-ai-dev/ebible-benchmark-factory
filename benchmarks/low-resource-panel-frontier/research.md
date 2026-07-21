# Research contract: exact frontier-model extension

## Decision

Determine whether any of the exact requested models should replace Claude
Fable 5 as the model advanced for low-resource translation, and inspect whether
its matched zero-, three-, and ten-example curve supports a later cardinality
confirmation.

This is a frozen extension of `low-resource-panel`, not a rewrite of its stored
evidence. It reuses the exact eight languages, 24 held-out source assignments,
600 approved-example indices, retrieval algorithm, prompt text, completion
caps, metrics, and corpus editions. The original run remains immutable at
`benchmark_results/low-resource-panel/20260720T213551Z-5d4f3fd1`.

## Exact model panel

The OpenRouter catalog was checked on 2026-07-20. No aliases or older model
versions are permitted:

| Key | Exact model ID | Reasoning | Input/output price per 1M |
|---|---|---|---:|
| `opus48` | `anthropic/claude-opus-4.8` | `low` | $5 / $25 |
| `kimi_k3` | `moonshotai/kimi-k3` | `low` | $3 / $15 |
| `terra56` | `openai/gpt-5.6-terra` | `none` | $2.50 / $15 |

Opus 4.8 and Kimi K3 do not advertise a reasoning-off setting, so their lowest
shared supported effort is frozen as `low`. Kimi defaults to `max` if omitted,
making the explicit per-trial override essential. Terra supports `none` and is
frozen with reasoning disabled. Requested effort, requested model, actual model,
provider, tokens, and reported cost are stored on every result.

## Panel and allocation

The outcome-independent panel remains Assyrian Neo-Aramaic, Limbu, Gata',
Usarufa, Martu Wangka, Kaiwá, Tzotzil, and Vwanji: eight languages from eight
families, six macroareas, and four scripts, all absent from FLORES-200.

Each new model receives the same allocation as every original model:

- 8 languages × 3 independent verses at ten examples = 24 calls/model;
- the first verse/language also at zero and three examples = 16 calls/model;
- 40 calls/model, 120 analyzed calls total;
- one separate Assyrian 0/3/10 smoke across all three models = 9 calls.

The three-example prompt is the exact prefix of the corresponding ten-example
retrieval. Failed or truncated calls remain zero-quality translations in the
intent-to-treat result.

## Inference frozen before calls

Sentence chrF++ is primary and languages receive equal weight. The primary
family contains exactly three paired ten-example contrasts: Opus 4.8 minus
stored Fable 5, Kimi K3 minus Fable, and GPT-5.6 Terra minus Fable. Each
language contributes the mean of its three verse-level differences. Use the
same hierarchical bootstrap over languages and then verses as the original
run, with Holm correction across these three incumbent comparisons.

Two chrF points remains the practical threshold. A new model displaces Fable on
this panel only when its lower 95% interval is above zero and its Holm-adjusted
p-value is below .05. If multiple models clear Fable, their direct pairwise
contrasts are secondary tie-breakers. All fifteen six-model pairwise contrasts,
per-language effects, failure rates, expected-script compliance, and costs are
reported descriptively.

Within each new model, the matched anchor estimates 3−0, 10−3, and 10−0. These
one-verse-per-language curves remain directional screens. An interval crossing
zero is not equivalence, and this run cannot establish a universal cardinality
optimum.

## Execution and cost gate

Use one immutable extension run with nine workers. The runner randomizes and
interleaves all three models while allowing up to nine in-flight calls, which
reduces wall-clock time without creating separate-run time confounding or
registry contention. Resume only the same manifest and signature.

Observed token profiles repriced at the exact catalog rates project roughly
$1.20 for the 120-call run and about $0.10–$0.15 for smoke. Stop after smoke if
any actual model differs, reasoning settings are rejected, ordinary translation
repeatedly reaches the frozen cap, or projected total exceeds $2.00. The runner
does not enforce a live dollar ceiling, so this review is operational rather
than automatic.

## Claim boundary

This is a budgeted screen on the same eight languages used to select the
incumbent. It is a clean paired model extension but not a new-language
confirmation. Any winner still requires an independently selected language
panel before becoming a general low-resource policy.

## Status

Completed. The design was frozen in commit `0715a45` before any paid
extension-model calls.

## Execution record

Offline validation produced 120 trials, 40 condition units, three exact model
arms, and no audit warnings. The separate nine-call Assyrian smoke completed
successfully for all models at a reported cost of $0.0979. Requested and actual
model IDs matched, reasoning was `low` for Opus and Kimi and `none` for Terra,
and no smoke output reached its completion cap.

The 120-call run used nine interleaved workers and completed in about three
minutes. All 40 requests per model returned the exact requested model ID. Opus
was served by Azure for 25 calls and Anthropic for 15, Kimi by Moonshot AI for
40, and Terra by OpenAI for 40. The run cost $1.0132 in total: $0.4830 for
Opus, $0.3419 for Kimi, and $0.1883 for Terra. Two Kimi zero-shot calls were
truncated and remain zero-quality failures in the intent-to-treat analysis;
the other 118 calls, including every ten-example call, succeeded.

The immutable evidence is stored at:

- `benchmark_results/low-resource-panel-frontier/smoke-20260721T023957Z-cca7141a`
- `benchmark_results/low-resource-panel-frontier/20260721T024042Z-12ad0847`

The combined analyzer verified exact agreement between old and new runs for all
40 condition units, 120 extension prompt hashes, 600 approved indices, 24
evaluation units, selection hashes, source hash, and eight target hashes.

## Result

The primary ten-example ranking was Fable 38.10 chrF++, Terra 35.53, Opus
35.35, Kimi 33.01, Sonnet 29.55, and Qwen 18.79. None of the exact new models
cleared the frozen Fable replacement rule:

| Challenger − Fable | chrF++ effect (95% CI) | Holm p |
|---|---:|---:|
| Claude Opus 4.8 | −2.75 `[-10.32, +4.87]` | 0.9226 |
| Kimi K3 | −5.09 `[-14.11, +3.52]` | 0.7833 |
| GPT-5.6 Terra | −2.57 `[-11.64, +6.69]` | 0.9226 |

Retain Fable as the panel incumbent. The close Fable/Terra/Opus ordering is
unresolved, not tied. Terra is the best candidate for independent confirmation
because its 24 ten-example calls cost $0.1475, about 80% less than Fable's
stored $0.7426, while producing no unusable outputs. This benchmark did not
predeclare a noninferiority test, so it cannot establish that Terra is
equivalent to Fable.

The matched one-verse-per-language anchors were directional. Terra improved
from 30.15 at three examples to 33.49 at ten, an effect of +3.34
`[+1.92, +4.82]`; Kimi improved by +4.81 `[+2.96, +7.02]`. Opus was flat at
−1.31 `[-5.63, +2.91]`, as Fable had been. These curves suggest that the
economical context count may be model-specific and should not be generalized
from Fable alone.

The extension calls ran after the incumbent calls. Prompts and evaluation units
were exact matches, but provider and temporal drift were not controlled
contemporaneously. The extension also omitted the optional temperature field
because Kimi and Terra do not advertise it, while the original run requested
temperature 0.0. A replacement decision should use a new, independently
selected language panel with Fable and the chosen challenger run together.
