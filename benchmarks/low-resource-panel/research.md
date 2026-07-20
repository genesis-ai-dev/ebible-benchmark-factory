# Research contract: budgeted low-resource model screen

## Why this benchmark exists

The preceding context-cardinality studies repeatedly used English → Swahili.
They are legitimate pair-specific results, but they cannot answer how a model
performs on low-resource translation in general. Repeating a single language
more precisely would spend more while leaving the central generalization gap
untouched.

An older `EBibleBenchmarks/benchmarks/multi-language` script did cover many
targets, but it labeled resource level by the number of nonempty Bible verses,
randomly sampled translation files rather than a documented language panel,
used only a 10-shot condition, used a process-randomized Python hash for verse
selection, and could silently omit failed calls. Its stored results are useful
exploratory history, not evidence for the claim preregistered here.

The first draft of this replacement benchmark was also badly matched to the
decision: it proposed 1,440 calls across three extremely inexpensive small
models. That would have bought precision on an uninteresting model panel. This
revision instead spends at most 129 calls including smoke on Claude Fable 5,
Claude Sonnet 4.6, and Qwen 3.5 9B as the inexpensive baseline.

## Decision and claim boundary

Choose which of Fable, Sonnet, or Qwen should advance to a larger low-resource
translation evaluation, and determine whether the direction of the 0/3/10 gold
example curve justifies a focused confirmation run. This is a screening design:
it can identify large, consistent differences but cannot prove a close model
ranking or a small cardinality optimum.

The panel has eight target languages from eight Glottolog families, six
macroareas, and four scripts. Every ISO 639-3 code is absent from the official
FLORES-200 language inventory. This is an outcome-blind subset of the originally
frozen 12-language panel: it keeps every macroarea and script while using one
family per language.

Absence from FLORES-200 is a reproducible underrepresentation proxy, not a
complete measurement of training data. The zero-example anchor tests the second
half of the assumption: whether each selected model actually has a weak natural
baseline. A language with a strong baseline remains in the analysis.

| ISO | Language | Family | Macroarea | Tested script |
|---|---|---|---|---|
| aii | Assyrian Neo-Aramaic | Afro-Asiatic | Eurasia | Syriac |
| lif | Limbu | Sino-Tibetan | Eurasia | Devanagari |
| gaq | Gata' | Austroasiatic | Eurasia | Odia |
| usa | Usarufa | Nuclear Trans New Guinea | Papunesia | Latin |
| mpj | Martu Wangka | Pama-Nyungan | Australia | Latin |
| kgk | Kaiwá | Tupian | South America | Latin |
| tzo | Tzotzil | Mayan | North America | Latin |
| wbi | Vwanji | Atlantic-Congo | Africa | Latin |

The source is English ULB. The target corpus is the named eBible edition, so a
result concerns that written variety and orthography rather than every dialect
or script associated with its ISO code.

## Model and reasoning panel

The exact OpenRouter slugs are:

- `anthropic/claude-fable-5`, reasoning effort `low` because Fable rejects off;
- `anthropic/claude-sonnet-4.6`, reasoning disabled;
- `qwen/qwen3.5-9b`, reasoning disabled and treated as the cheap baseline.

The catalog snapshot on 2026-07-20 listed Fable at $10/M input and $50/M
output tokens, Sonnet at $3/M and $15/M, and Qwen at $0.10/M and $0.15/M.
Temperature is zero and the Latin-target completion cap is 256 tokens. Requested effort is
stored on every trial, so Fable's required reasoning does not silently turn on
reasoning for the other models. The operational smoke showed that 256 tokens is
too short for Syriac tokenization, so non-Latin targets use a 768-token cap;
Latin targets retain 256. The cap is a ceiling, not a request to generate more.

## Budgeted allocation

Each language receives three independently selected held-out source verses.
Every model translates all three with ten retrieved approved examples. The first
verse for each language is also translated by every model with zero and three
examples. The three-example prompt is an exact prefix of the same top-ten
retrieval.

This creates:

- 8 languages × 3 verses × 3 models at `k=10` = 72 calls;
- 8 matched anchor verses × 2 extra counts × 3 models = 48 calls;
- 120 analyzed calls total;
- one separate Assyrian anchor smoke across all counts and models = 9 calls;
- 129 paid calls including smoke.

The smoke is excluded from the full estimate. The Assyrian anchor comes first
only so `--smoke 3` exercises a non-Latin target, all three context sizes, the
three exact models, and Fable's required reasoning setting.

### Why the example count is not randomized across unrelated verses

Randomly assigning 0, 3, or 10 examples to many different verses would be
unbiased, but under this small budget ordinary verse difficulty would add a lot
of noise to the context comparison. The matched anchor design asks the same
model to translate the same source at all three counts, directly isolating the
prompt change. Call order is still randomized to distribute provider drift.

The extra two `k=10` verses per language spend the remaining budget on the main
production comparison: which model is strongest with the current maximum of ten
approved examples. This asymmetric allocation is intentional and frozen before
any panel calls.

## Sampling and leakage controls

The 24 held-out language–verse units are independently assigned rather than
repeating three English verses in all languages. A separate pool of 600 verses
is available to retrieval. Both sets come from the intersection of valid rows
across all eight panel corpora. Exact normalized English duplicates are grouped
before deterministic selection, so no held-out source is duplicated in the
approved pool. Panel order, corpus hashes, evaluation assignment, retrieval
pool, and seed are frozen under `data/`.

## Estimands and decision rules

Sentence chrF++ is primary. Means weight each language equally regardless of
Bible length.

The co-primary family contains all three pairwise model contrasts at ten
examples. Each language contributes the mean of its three paired verse-level
differences. Uncertainty uses a hierarchical bootstrap over languages and then
verses, with Holm adjustment across the three contrasts. Two chrF points is the
practical threshold.

Secondary matched-anchor estimands are 3−0, 10−3, and 10−0 within each model.
They use one paired source per language and are explicitly a directional screen.
Report all intervals, the observed language-level minimum detectable effect,
per-language scores, failures, format repairs, actual model, provider, token
use, cost, and non-Latin-script compliance.

Claim a panel model winner only if its lower interval is above zero against both
alternatives and both Holm-adjusted p-values are below .05. Claim ten examples
best for that model only if both 10−0 and 10−3 lower intervals are above zero.
Otherwise report the question as unresolved. Confirmation on a new,
independently selected language panel is required before broad product policy.

## Cost gate

Stored Fable, Sonnet, and Qwen cardinality runs provide observed prompt and
completion token counts at zero and ten examples. The first Assyrian smoke then
showed substantially higher tokenization for Syriac. Combining those observations
projects roughly $1.25 for the full screen. Stop and review if the corrected smoke
projects more than $2.00 for the full run, if any requested model is substituted,
or if failures or truncations exceed 2%.

## Smoke execution log

- A preflight attempt stopped before any API call because the unquoted catalog
  date was parsed as a YAML date and could not be serialized into the manifest.
- Smoke `20260720T213228Z-low-resource-panel-3ddc545e` used the planned nine
  calls and cost $0.1052. All requested/actual models and reasoning settings
  matched. Eight outputs reached the inherited 256-token cap and were excluded;
  the one complete Qwen zero-shot output used Hebrew rather than Syriac. This
  smoke is operational evidence only and will never be pooled with the full run.
- In response, the non-Latin completion ceiling was raised to 768 while the
  Latin ceiling remained 256. The prompts, targets, retrieval, estimands, and
  call allocation did not change.
- Corrected smoke `20260720T213430Z-low-resource-panel-8ca37e00` cost $0.1330.
  Fable and Sonnet completed all three Assyrian conditions in the expected
  Syriac script. Qwen completed zero and ten examples, but its three-example
  response repeated one Syriac token until the 768-token ceiling. That was
  retained as a genuine model failure rather than retried into a better result.

## Full execution

Run `20260720T213551Z-low-resource-panel-5d4f3fd1` completed all 120 frozen
trials for a reported API cost of $1.3569. An interim review interrupted the run
after 36 checkpoints because failures crossed the 2% review threshold. The raw
outputs showed repetition and unwanted long-form output rather than an API or
data fault, so the same immutable run was resumed. Its manifest and trial
signature matched, and no prompt, target, arm, or cap was changed.

Including the initial cap-diagnostic smoke and its corrected replacement, the
research program made 138 paid calls for $1.5952. Only the frozen 120-call full
run contributes to quality estimates.

The requested model was the actual model for 119 calls. The remaining Fable
call returned empty output after exhausting four attempts, so no actual model
or provider was reported. The recorded providers were Google for the other 39
Fable calls, Anthropic or Amazon Bedrock for all 40 Sonnet calls, and Venice or
Together for all 40 Qwen calls.

## Results

The primary intent-to-treat analysis keeps exhausted, truncated, or otherwise
unusable completions as zero-quality translations. It compares the same three
ten-example verses per language and weights each of the eight languages
equally.

| Model | Macro mean chrF++ | Failed k=10 calls | Reported k=10 cost |
|---|---:|---:|---:|
| Claude Fable 5 | 38.10 | 2/24 | $0.7426 |
| Claude Sonnet 4.6 | 29.55 | 3/24 | $0.2146 |
| Qwen 3.5 9B | 18.79 | 7/24 | $0.0062 |

The predeclared pairwise contrasts were:

| Contrast | Mean chrF++ difference | 95% hierarchical-bootstrap CI | Holm p |
|---|---:|---:|---:|
| Fable − Sonnet | +8.54 | [+2.94, +15.02] | .0033 |
| Fable − Qwen | +19.30 | [+6.23, +33.66] | .0058 |
| Sonnet − Qwen | +10.76 | [+1.48, +21.28] | .0212 |

Fable therefore meets the preregistered rule for a resolved winner on this
panel. The ordering is not merely a consequence of scoring unusable outputs as
zero: a post-hoc successful-pair sensitivity estimated Fable − Sonnet at +7.64
`[+1.61, +14.29]`, Fable − Qwen at +13.83 `[+4.55, +24.14]`, and Sonnet − Qwen
at +6.43 `[+1.03, +11.77]`. Because that sensitivity conditions on success, it
is diagnostic rather than a replacement for the primary result.

### Gold example-count curve

The matched anchor uses the same one verse per language at zero, three, and ten
examples. Parentheses report unusable calls out of eight.

| Model | k=0 chrF | k=3 chrF | k=10 chrF | 3−0 (95% CI) | 10−3 (95% CI) |
|---|---:|---:|---:|---:|---:|
| Fable | 25.56 (0) | 34.35 (1) | 34.18 (1) | +8.80 [+1.09, +15.52] | −0.17 [−10.83, +9.20] |
| Sonnet | 6.96 (4) | 23.11 (1) | 27.58 (1) | +16.15 [+8.82, +22.44] | +4.47 [+1.73, +7.68] |
| Qwen | 6.41 (2) | 16.93 (2) | 16.39 (3) | +10.52 [+1.30, +18.51] | −0.53 [−13.53, +11.69] |

The reliable economical conclusion for the winning model is not “ten is
optimal.” For Fable, three examples resolved above zero, while ten did not
resolve above three. Its 10−3 point estimate was essentially flat. The
successful-triplet sensitivity says the same thing: among six languages with
all three Fable outputs, 10−3 was +1.08 `[-0.68, +2.74]`. This does not prove
that three and ten are equivalent; one anchor per language is too small for a
non-inferiority claim.

The curve is model-dependent. Sonnet was the only model whose ten-example arm
resolved above three in both the intent-to-treat analysis and the four-language
successful-triplet sensitivity. Its zero-shot cell also failed on four of eight
languages, so the large 0−10 product effect combines translation quality and
prompt-following reliability. Qwen's 10−3 contrast remained unresolved.

### Reliability and script behavior

Across all 40 calls per model, Fable had 3 unusable outputs, Sonnet 8, and Qwen
11. Twenty-one of the 22 failures hit a completion ceiling after repetition or
unwanted extended output; one Fable response remained empty after retries.
These are operational model outcomes under the frozen direct-translation
prompt, not silently discarded infrastructure errors.

At ten examples, every usable Fable and Sonnet output for Assyrian, Limbu, and
Gata' contained the expected non-Latin script. Qwen's compliance was 67% for
Assyrian, 67% for Limbu, and 100% for Gata'.

## Decision and limitations

Advance Fable to a new low-resource confirmation panel. If conserving prompt
tokens, use three approved retrieved examples as the current default for Fable;
the present data do not show a benefit from increasing it to ten. Keep the
model choice and example-count choice separate: Sonnet showed a different
curve.

This remains an eight-language screen with three primary verses per language
and only one matched cardinality anchor. chrF++ uses one corpus reference and
cannot directly measure every acceptable translation. FLORES absence is an
underrepresentation proxy, not proof of each model's training exposure. The
high unusable-output rate also makes reliability part of the measured product
performance. Confirm the Fable ranking on independently selected languages and
verses before claiming a general low-resource winner.

## Status

Executed and analyzed on 2026-07-20. Raw trials, immutable manifests, smoke
runs, and the generated panel report are preserved under
`benchmark_results/low-resource-panel/`.
