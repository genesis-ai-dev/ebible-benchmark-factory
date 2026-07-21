# Research contract: GPT-5.6 Luna language capability profile

## Decision

Determine whether GPT-5.6 Luna with 20 branching-retrieved, approved gold
examples is operationally robust enough across a deliberately varied language
panel to merit broader translation trials. Identify language or script
conditions that need targeted follow-up. This is a capability profile, not
another example-count experiment.

## Frozen design

Run the exact model `openai/gpt-5.6-luna` with reasoning disabled and
temperature omitted. Every call receives 20 approved gold examples. This count
is fixed because the preceding Luna cardinality experiment found a positive
20-minus-10 secondary effect; it is the quality-first setting worth profiling
on new languages.

The panel contains 20 languages, 13 families, all six Glottolog macroareas, and
10 scripts:

| Written-resource proxy | Languages |
|---|---|
| Sparse (8) | Assyrian Neo-Aramaic, Limbu, Gata', Usarufa, Martu Wangka, Kaiwá, Tzotzil, Vwanji |
| Moderate (6) | Bengali, Tamil, Nepali, Swahili, Hausa, Haitian Creole |
| Broad (6) | Japanese, Modern Standard Arabic, Mandarin Chinese, Indonesian, French, Russian |

The tier is frozen without inspecting outcomes. “Sparse” means no dedicated
Wikipedia edition in the official Wikimedia site matrix and absence from
FLORES-200. “Moderate” means presence in FLORES-200 and 25,000–250,000
Wikipedia content pages. “Broad” means presence in FLORES-200 and at least
750,000 content pages. This is a transparent written-resource proxy, not a
measurement of Luna's training exposure.

Five held-out English source verses are shared across all 20 languages, one
from each frozen New Testament stratum:

| Slot | Stratum | Reference |
|---:|---|---|
| 1 | Gospels | Matthew 24:41 |
| 2 | Acts | Acts 5:37 |
| 3 | Pauline epistles | 1 Corinthians 3:21 |
| 4 | General epistles | 1 John 5:11 |
| 5 | Revelation | Revelation 20:10 |

This cross-product yields exactly 100 full-run calls. The five sources and a
600-verse approved retrieval pool were deterministically selected from indices
valid in all 20 corpora after excluding normalized source groups used in prior
benchmarks. Retrieval is performed once per English source, and those same 20
example indices are localized into each target corpus. The call order is
randomized and execution uses 12 workers.

The separate three-call smoke covers Assyrian Neo-Aramaic, Bengali, and
Japanese on the same source verse, thereby checking one language from each
tier and three non-Latin scripts before the full run.

## Outcomes and inference frozen before calls

The primary descriptive estimand is the equal-language mean sentence chrF++
across the 20-language panel. Tier means receive equal weight per language.
Uncertainty uses a blocked hierarchical bootstrap that resamples languages
within tier and the five shared source slots. Broad-minus-sparse,
broad-minus-moderate, and moderate-minus-sparse contrasts are exploratory and
descriptive; they are not causal effects of language resources.

Each language receives a five-verse mean, verse distribution, and
verse-bootstrap interval. These are screens, not precise rankings. A language
is operationally flagged if at least two of five calls are unusable, truncated,
empty, or in the wrong script. Mean chrF++ below 20 is a predeclared descriptive
quality-watch flag. Failures remain in the intent-to-treat analysis as empty
translations.

Execution reporting includes actual model, provider, reasoning tokens, finish
reason, prompt tokens, format repair, output script, source copying,
repetition, and reported API cost.

## Cost gate

The preceding Luna k=20 cell averaged about $0.003181 per call. The full run is
projected at $0.35, with a conservative stop-and-review ceiling of $0.65 to
allow for higher tokenization in some scripts. The smoke is three additional
calls. The full run proceeds only if the smoke uses the exact model, reports no
reasoning tokens, produces usable in-script translations without truncation,
and projects below the ceiling.

## Claim boundary

Five Bible verses per language can reveal gross operational or quality
failures and give a useful capability map, but cannot establish an exact
language ranking. Bible text may be memorized by the model. A single eBible
reference per language also differs in age, orthography, literalness, and
edition quality. Cross-language chrF++ is affected by morphology and writing
system as well as translation quality. Therefore resource-tier associations
are descriptive, and any apparent language-specific failure needs a larger,
fresh confirmation set and preferably human review.

## Pre-full smoke gate

The design was frozen in commit `92bb937` before any profile calls. The
three-call smoke then passed: exact `openai/gpt-5.6-luna` through Azure, zero
reasoning tokens, normal stop reasons, three usable in-script translations, no
format repair, and no truncation. It cost $0.009964. The direct mean-cost
projection for 100 full calls is $0.3321, below both the $0.35 planning estimate
and the frozen $0.65 stop-and-review ceiling. No design or inference setting was
changed after the smoke.

## Status

Frozen and cleared for full execution. Offline validation and the custom audit
passed for all 100 trials, including 2,000 localized approved examples, exact
shared retrieval indices, historical-source exclusion, model settings,
completion caps, and smoke composition. Results are appended only after
immutable execution.

## Results (added after execution)

The immutable full run is
`benchmark_results/luna-language-profile/20260721T145427Z-546e3682` (run ID
`20260721T145427Z-luna-language-profile-546e3682`, trials SHA-256
`d3136bff79794a59837be862bce1f4f88906418edb7007bcc62a2c9c69e05a43`).
It completed on 2026-07-21 with 100/100 usable translations. Every call used
exact `openai/gpt-5.6-luna`; 99 routed through Azure and one through OpenAI.
All reported zero reasoning tokens. There were no empty, truncated,
wrong-script, source-copy, or repetition failures.

The equal-language mean was 47.79 chrF++ `[39.62, 56.75]`. By the frozen
written-resource proxy, sparse languages averaged 34.19 `[24.63, 45.24]`,
moderate languages 57.92 `[47.06, 68.42]`, and broad languages 55.79
`[38.82, 72.09]`. Exploratory broad-minus-sparse was +21.60
`[+1.91, +40.71]`, and moderate-minus-sparse was +23.73
`[+13.66, +33.78]`. Broad-minus-moderate was unresolved at −2.13
`[−20.62, +15.35]`. These are descriptive associations, not effects of
resource availability or training exposure.

No language met the predeclared operational-failure or quality-watch rule.
Russian (77.90), French (72.72), and Tamil (65.98) had the highest reference
agreement. Mandarin Chinese (20.11), Kaiwá (21.83), Usarufa (23.72), and Martu
Wangka (25.21) had the lowest. Four of five Martu Wangka outputs and four of
five Kaiwá outputs omitted the requested XML wrapper, as did one Gata' output;
all nine were parsed locally and remained valid translations. Three complete
translations carried a provider `content_filter` finish label and were scored
normally.

A post-hoc manual inspection of all five Mandarin outputs found faithful,
fluent paraphrases of the English sources despite low character overlap with
the single references. For example, the Acts 5:37 output and reference express
the same events using substantially different Chinese wording. Mandarin is
therefore a clear warning that cross-language chrF++ can diagnose reference
agreement, not language competence by itself; it is not evidence of a Luna
translation failure.

The full run cost $0.272725, below the projection and ceiling, with a mean of
2,284 prompt tokens per call. The practical decision is to advance Luna as an
operationally robust candidate across this panel, while requiring human review
and a larger fresh set before making language-specific quality claims. The next
useful confirmation is a deeper human-rated sample for the apparent low-score
languages, especially Mandarin, Kaiwá, Usarufa, and Martu Wangka, rather than a
larger indiscriminate model run.

## Post-hoc reference-free rescore (added after the primary interpretation)

No translation was regenerated. The same 100 stored English sources and Luna
outputs were scored offline with
`google/metricx-24-hybrid-large-v2p6-bfloat16` in reference-free QE mode. The
gold references were not passed to MetricX. Google's official MetricX code was
pinned at commit `fc4978eb064670f7cc33e93ea4f52d38396b8ae6`; the model revision
was `febb720e29a059df2e8af3ffd71dcdc9e0a24910`. The MetricX evidence SHA-256 is
`a7063422dd91361ae839f2259400188a859c6b0196851fd8993b57e089063af6`.
The bfloat16 Large checkpoint scored all 100 outputs on CPU in 83 seconds, with
no Luna or other translation API calls.

MetricX-QE reversed the Mandarin diagnosis. Mandarin averaged 2.84 predicted
error (lower is better), second-best of the 20 languages behind French at 2.67.
The same Mandarin outputs ranked last under chrF++ (20.11), default-tokenizer
BLEU (0.00), and TER (100.00). Rescoring only Mandarin BLEU with SacreBLEU's
Chinese tokenizer raised the unchanged outputs to 24.91, confirming that the
zero was partly a tokenizer artifact; BLEU still retains the single-reference
overlap limitation.

MetricX-QE tier means were 14.48 for sparse, 3.98 for moderate, and 3.63 for
broad written-resource languages. Its language-mean quality ranks correlated
only 0.50–0.54 with the three lexical metrics, while chrF++, BLEU, and TER
correlated 0.93–0.95 with one another. This supports using a source-aware,
reference-free metric alongside rather than replacing the frozen lexical
scores after the fact.

This rescore is exploratory and does not retroactively change the preregistered
estimand. Chinese is represented in modern MT metric evaluations, making the
Mandarin correction credible. MetricX is not validated for several languages
in the sparse tier, so their absolute scores remain provisional and require
bilingual human review.
