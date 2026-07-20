# Research contract: low-resource multilingual model panel

## Why this benchmark exists

The preceding context-cardinality studies repeatedly used English → Swahili.
They are legitimate pair-specific results, but they cannot answer how a model
performs on low-resource translation in general. Repeating a single language
more precisely would spend more while leaving the central generalization gap
untouched.

An older `EBibleBenchmarks/benchmarks/multi-language` script did cover many
targets, but it does not settle this decision either. It labeled resource level
by the number of nonempty Bible verses, randomly sampled translation files
rather than a documented language panel, used only a 10-shot condition, used a
process-randomized Python hash for verse selection, and could silently omit
failed calls. Its stored results are useful exploratory history, not evidence
for the claim preregistered here.

## Decision

Choose a low-cost default model for starting an underrepresented-language
translation project, and decide whether its production prompt should retrieve
ten approved examples. Do not choose a universal model if the ranking varies
materially by language or the language-clustered intervals remain unresolved.

## Claim boundary and language panel

The panel has 12 target languages from 12 Glottolog families, six macroareas,
and four scripts. Every ISO 639-3 code is absent from the official FLORES-200
language inventory. Selection was based on external coverage, linguistic
diversity, available aligned eBible text, and shared-index feasibility—not on
the candidate models' translation scores.

Absence from FLORES-200 is a reproducible underrepresentation proxy, not a
complete measurement of training data. The zero-example arm therefore tests the
second half of the definition: whether the selected models actually have weak
natural baselines. A language with a strong baseline remains in the analysis;
it is evidence against our assumption, not a row to remove.

| ISO | Language | Family | Macroarea | Tested script |
|---|---|---|---|---|
| usa | Usarufa | Nuclear Trans New Guinea | Papunesia | Latin |
| mpj | Martu Wangka | Pama-Nyungan | Australia | Latin |
| kgk | Kaiwá | Tupian | South America | Latin |
| tzo | Tzotzil | Mayan | North America | Latin |
| bzd | Bribri | Chibchan | North America | Latin |
| arl | Arabela | Zaparoan | South America | Latin |
| wbi | Vwanji | Atlantic-Congo | Africa | Latin |
| aii | Assyrian Neo-Aramaic | Afro-Asiatic | Eurasia | Syriac |
| lif | Limbu | Sino-Tibetan | Eurasia | Devanagari |
| gaq | Gata' | Austroasiatic | Eurasia | Odia |
| aai | Arifama-Miniafia | Austronesian | Papunesia | Latin |
| dgr | Dogrib | Athabaskan-Eyak-Tlingit | North America | Latin |

The source is English ULB. The target corpus is the named eBible edition, so the
result concerns that written variety and orthography rather than every dialect
or script associated with the ISO code.

## Model and prompt panel

Three inexpensive open-weight model families are frozen at exact OpenRouter
slugs:

- `qwen/qwen3.5-9b`
- `google/gemma-3-27b-it`
- `mistralai/mistral-small-3.2-24b-instruct`

The OpenRouter catalog on 2026-07-20 listed all three at $0.10 per million input
tokens; Qwen output was $0.15 per million and Gemma/Mistral output was $0.30 per
million. Reasoning is disabled, temperature is zero, and the completion cap is
256 tokens.

Each model receives exactly two conditions:

- `k00`: the final English verse and no examples;
- `k10`: the same final verse plus the same ten branching-BM25 retrieved gold
  source/target examples.

No arm goes beyond ten examples. Prompts are identical across models within a
language, example count, and held-out verse.

## Sampling and leakage controls

Twenty shared English verses are evaluated in all 12 languages. A separate pool
of 600 verses is available to retrieval. Both sets come from the intersection
of valid rows across all panel corpora. Exact normalized English duplicates are
grouped before deterministic selection, so no held-out source is duplicated in
the approved pool. The language panel, corpus hashes, pool, evaluation set, and
selection algorithm are frozen under `data/` before any panel calls.

The factorial design has 240 language×verse units, six arms, and 1,440 calls.
The separate smoke uses the first shared verse in each language: 12 units and 72
calls. Smoke rows are never pooled into the full estimate.

## Estimands and decision rules

Sentence chrF++ is primary. Means weight each language equally regardless of
Bible length. The primary family contains all three pairwise model differences
at ten examples. For each contrast, first average paired verse differences
within language, then estimate the equal-language mean with a hierarchical
bootstrap that resamples languages and verses. Adjust the three primary
p-values with Holm; report effect sizes and intervals regardless.

Secondary estimands are the 10-minus-0 example effect within each model, using
the same language-clustered method. Two chrF points is the practical threshold.
Report each language separately, plus failures, format repairs, actual model,
provider, token use, cost, and non-Latin-script compliance diagnostics.

Claim a general panel winner only if the highest macro-average model has a
positive interval against both alternatives. Otherwise report the ranking as
descriptive and make no universal choice. Confirmation on a new, independently
selected language panel is required before broad product policy.

## Cost gate

Existing prompt sizes and the frozen catalog rates imply roughly $0.15 for the
full 1,440-call screen plus about one cent for smoke. Because tokenization can be
larger for the non-Latin targets, stop and review if the smoke projects more
than $0.50 for the full run, if any requested model is substituted, or if
failures/truncations exceed 2%.

## Status

Designed and frozen; not yet executed. Run offline validation and the 12-unit
stratified smoke before requesting approval for the full paid run.
