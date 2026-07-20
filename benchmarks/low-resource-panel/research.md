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
Temperature is zero and the completion cap is 256 tokens. Requested effort is
stored on every trial, so Fable's required reasoning does not silently turn on
reasoning for the other models.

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
completion token counts at zero and ten examples. Scaling those observations to
8 zero-shot, 8 three-shot, and 24 ten-shot calls per model projects roughly
$0.80 for the full screen; the nine-call smoke should add only a few cents.
Non-Latin tokenization could be more expensive, so stop and review if smoke
projects more than $2.00 for the full run, if any requested model is substituted,
or if failures or truncations exceed 2%.

## Status

Redesigned and frozen; not yet executed. Run offline validation and the
nine-call Assyrian smoke before requesting approval for the 120-call full screen.
