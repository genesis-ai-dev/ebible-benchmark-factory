# eBible Benchmark Factory

eBible Benchmark Factory turns a conversational translation-research question
into a reproducible benchmark. It is both a Python library for paired eBible
experiments and an installable Codex skill that helps design new benchmarks,
run them through OpenRouter, and preserve the evidence.

The goal is not a fixed leaderboard. The goal is to manufacture trustworthy new
benchmarks for questions such as:

- Does a prompting technique improve translation?
- How should relevant examples and immediate passage context be balanced?
- Do unreviewed drafts help locally but hurt when admitted to global memory?
- Which retrieval strategy improves downstream translation rather than merely
  an offline coverage score?
- Does a target representation, script transformation, or model change help a
  genuinely low-resource language?

### Claim scope before benchmark depth

A single language pair can justify only a pair-specific claim. Research meant
to guide low-resource translation in general must preregister multiple
outcome-independently selected languages, cover diverse families/regions/scripts,
and treat language as the top-level inferential unit. Corpus verse count is not
a proxy for language-resource level. This rule exists specifically to prevent a
precise single-pair result from being mistaken for multilingual evidence.

## What the factory standardizes

- aligned one-verse-per-line corpus loading and content hashes;
- frozen approved pools, held-out targets, and passage windows;
- branching BM25, plain BM25, and deterministic random retrieval;
- paired prompt construction with explicit final-source retention;
- OpenRouter calls with requested model, actual model, provider, token, retry,
  response, and optional cost tracking;
- shuffled concurrent execution and resumable JSONL checkpoints;
- chrF++, BLEU, TER, word-level editing effort, paired bootstrap intervals,
  observed MDE, equivalence-band diagnostics, and Holm correction;
- immutable run manifests, reports, and a searchable SQLite registry;
- an agent workflow for creating a new benchmark without bypassing leakage and
  inference guardrails;
- a frozen English-source language panel that jointly gates NT completeness,
  FLORES/Wikipedia resource, and Glottolog family diversity. See
  [`panels/english-nt-complete-v1`](panels/english-nt-complete-v1);
- reusable gold extracts and 10-shot drafts under
  [`benchmark-data/`](benchmark-data), starting with three sparse languages.

Novel research logic stays in a small benchmark module. Infrastructure and
scientific bookkeeping stay in the library.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
```

Set:

```bash
OPENROUTER_API_KEY=...
EBIBLE_CORPUS_DIR=/absolute/path/to/ebible/corpus
```

The corpus directory is external because the full eBible corpus is large. A
source file, target file, and optional `vref.txt` must have identical line
counts. API credentials are loaded only at execution time and are never written
to run artifacts.

Choose an open-source license before publishing this repository.

## Quick start

Inspect the data:

```bash
ebiblebench inspect-corpus \
  "$EBIBLE_CORPUS_DIR/eng-engULB.txt" \
  "$EBIBLE_CORPUS_DIR/swh-swhulb.txt" \
  --vrefs "$EBIBLE_CORPUS_DIR/vref.txt"
```

Select or reproduce a language panel without model calls:

```bash
ebiblebench select-panel --corpus-dir "$EBIBLE_CORPUS_DIR"
```

Freeze or generate a traces dataset. Gold sampling is offline; drafts require
`--yes` after a dry run:

```bash
ebiblebench traces-sample benchmark-data/low-resource-traces-v1
ebiblebench traces-generate benchmark-data/low-resource-traces-v1 --dry-run
ebiblebench traces-generate benchmark-data/low-resource-traces-v1 --yes
ebiblebench traces-enrich benchmark-data/low-resource-traces-v1
```

Validate a bundled benchmark without making API calls:

```bash
ebiblebench validate benchmarks/prompt-ab
```

Run a separate five-unit smoke experiment after approving its cost:

```bash
ebiblebench run benchmarks/prompt-ab --smoke 5 --yes
```

Then run the complete frozen design:

```bash
ebiblebench run benchmarks/prompt-ab --yes
ebiblebench runs
```

`ebiblebench run` refuses paid calls without the explicit `--yes` flag.
New benchmark scaffolds default to `anthropic/claude-sonnet-4.6` with reasoning
explicitly disabled. Existing frozen plans retain the model that produced their
stored evidence. Use `execution.reasoning_effort` or `--reasoning-effort` to opt
into a different reasoning level.

## Create a benchmark

```bash
ebiblebench new relevance-markup \
  --question "Does highlighting retrieval-matched source text improve translation?"
```

This creates:

```text
benchmarks/relevance-markup/
├── plan.yaml
├── benchmark.py
└── research.md
```

The default module changes one instruction:

```python
from ebiblebench.builders import TranslationArm, build_translation_trials

ARMS = (
    TranslationArm(name="baseline"),
    TranslationArm(
        name="treatment",
        instruction="Focus on the marked source spans.",
    ),
)

def build_trials(context):
    return build_translation_trials(context, ARMS)
```

Use `TranslationArm` options to change retrieved-example count, retrieval
strategy, gold/source/no passage context, instructions, or model. For stateful
project simulations and transformed representations, construct `TrialSpec`
objects directly while reusing `ExperimentContext` selections.

## Default benchmark patterns

- [`prompt-ab`](benchmarks/prompt-ab) changes one instruction.
- [`context-vs-retrieval`](benchmarks/context-vs-retrieval) tests prompt-budget
  allocation between 15 retrieved examples and 10 retrieved plus 5 immediate
  gold passage pairs.
- [`retrieval-strategies`](benchmarks/retrieval-strategies) compares branching
  BM25, plain BM25, and deterministic random retrieval.
- [`context-cardinality`](benchmarks/context-cardinality) tests how translation
  quality changes across nested, all-gold retrieved-example counts from 0 to 50.
- [`low-resource-panel`](benchmarks/low-resource-panel) is a completed
  8-language screen of Claude Fable 5, Claude Sonnet 4.6, and Qwen 3.5 9B. It
  uses 120 analyzed calls: three ten-example verses per language plus one
  matched 0/3/10 anchor. It is the default pattern for budgeted claims about
  underrepresented-language translation across languages rather than one pair.
- [`low-resource-panel-frontier`](benchmarks/low-resource-panel-frontier) is the
  exact-model extension pattern. It replays byte-identical stored prompts for
  Claude Opus 4.8, Kimi K3, and GPT-5.6 Terra, then verifies cross-run identity
  before comparing them with the original panel.
- [`low-resource-panel-luna`](benchmarks/low-resource-panel-luna) demonstrates a
  one-arm frozen extension: it validates 40 new Luna calls against immutable
  comparators and applies separate quality-superiority and economical-
  noninferiority decision rules.
- [`low-resource-panel-luna-cardinality`](benchmarks/low-resource-panel-luna-cardinality)
  tests Luna contemporaneously at 10, 15, and 20 nested gold examples on the
  same 24 multilingual evaluation verses.
- [`luna-language-profile`](benchmarks/luna-language-profile) profiles exact
  GPT-5.6 Luna at 20 gold examples across 20 languages, 13 families, six
  macroareas, and ten scripts using five shared held-out source verses.
- [`luna-self-assessment`](benchmarks/luna-self-assessment) asks exact GPT-5.6
  Luna to return a post-translation acceptance-probability score and review flag,
  then separates broad cross-language triage from within-language discrimination.
- [`agentic-translation-harness`](benchmarks/agentic-translation-harness) is a
  session-based pattern: one Codex agent translates a three-verse language
  project using either the frozen ten examples or a masked parallel corpus with
  local shell/code access and branching-BM25 search.
- [`agentic-exploration-instruction`](benchmarks/agentic-exploration-instruction)
  holds that project, model, corpus, and tools fixed while testing whether a
  mandatory passage, parallel, concordance, and completeness protocol changes
  agent behavior and translation quality.
- [`luna-prompt-vs-agent-confirmation`](benchmarks/luna-prompt-vs-agent-confirmation)
  is the fresh confirmation pattern: raw and agent Luna share full-corpus
  retrieval across a resource-stratified panel, with structural retries frozen
  before execution and language-clustered inference. Its follow-up demonstrates
  a same-session staged harness that supplies the exact top ten at launch,
  gates translation on completed research, and then resumes for translation.
- [`luna-gata-scene-brief`](benchmarks/luna-gata-scene-brief) and
  [`luna-scene-brief-panel`](benchmarks/luna-scene-brief-panel) are the
  Autopilot construe-then-perform pattern: a custom runner coalesces one
  span-level model call (and one construe call) across the verses in that
  span. Do not use `ebiblebench run` for those directories.

These are templates and regression examples. Their included hypotheses are not
claims until executed on a frozen target language, model, and held-out set.

## Executed research

- [`context-corrigibility`](benchmarks/context-corrigibility) progressively
  corrects a frozen bank of raw Qwen examples and measures downstream
  translation on fresh held-out verses. Its first complete run and raw evidence
  are preserved under
  [`benchmark_results/context-corrigibility`](benchmark_results/context-corrigibility).
- [`context-cardinality`](benchmarks/context-cardinality) measures the quality
  and cost curve for 0 through 50 nested, all-gold retrieved examples. Its first
  complete run and raw evidence are preserved under
  [`benchmark_results/context-cardinality`](benchmark_results/context-cardinality).
- [`context-cardinality-claude`](benchmarks/context-cardinality-claude) repeats
  that curve with Claude Sonnet 4.6, reasoning disabled, on an outcome-blind
  matched subset of 50 targets. Its smoke test, full run, and comparison are
  preserved under
  [`benchmark_results/context-cardinality-claude`](benchmark_results/context-cardinality-claude).
- [`context-cardinality-fable`](benchmarks/context-cardinality-fable) adds an
  exploratory 25-target replication with Claude Fable 5 at its lowest supported
  reasoning effort. Its execution attempts, clean run, and matched comparison
  are preserved under
  [`benchmark_results/context-cardinality-fable`](benchmark_results/context-cardinality-fable).
- [`low-resource-panel`](benchmarks/low-resource-panel) compares Fable, Sonnet,
  and Qwen across eight underrepresented languages while treating language as
  the inferential unit. Fable was the resolved ten-example panel winner; for
  Fable, three gold examples improved over zero but ten did not resolve above
  three. Its smoke runs, 120-call full run, and language-clustered analysis are
  preserved under
  [`benchmark_results/low-resource-panel`](benchmark_results/low-resource-panel).
- [`low-resource-panel-frontier`](benchmarks/low-resource-panel-frontier) adds
  the exact Opus 4.8, Kimi K3, and GPT-5.6 Terra models with 120 parallelized
  calls. No challenger resolved above Fable, while Terra supplied the strongest
  observed cost/quality tradeoff among the new models. The smoke, full run, raw
  responses, and combined analysis are preserved under
  [`benchmark_results/low-resource-panel-frontier`](benchmark_results/low-resource-panel-frontier).
- [`low-resource-panel-luna`](benchmarks/low-resource-panel-luna) adds exact
  GPT-5.6 Luna with reasoning disabled. Luna was the numerical runner-up and
  cheapest premium model, but narrowly missed the predeclared −2 chrF
  noninferiority screen against Terra. Its smoke, 40-call run, and seven-model
  analysis are preserved under
  [`benchmark_results/low-resource-panel-luna`](benchmark_results/low-resource-panel-luna).
- [`low-resource-panel-luna-cardinality`](benchmarks/low-resource-panel-luna-cardinality)
  reruns Luna at 10, 15, and 20 examples. Twenty improved over ten by +3.46
  chrF++ `[+0.31, +6.45]`, but neither five-example adjacent step resolved, so
  the frozen conservative policy retains ten pending confirmation. Its smoke,
  72-call full run, and language-clustered analysis are preserved under
  [`benchmark_results/low-resource-panel-luna-cardinality`](benchmark_results/low-resource-panel-luna-cardinality).
- [`luna-language-profile`](benchmarks/luna-language-profile) stress-tests Luna
  at 20 examples across 20 new and retained languages stratified by a frozen
  written-resource proxy. All 100 translations were usable and correctly
  scripted. Its raw calls, language-aware analysis, and limitations are
  preserved under
  [`benchmark_results/luna-language-profile`](benchmark_results/luna-language-profile).
- [`luna-self-assessment`](benchmarks/luna-self-assessment) asks Luna for a
  post-translation acceptance score and review flag on 40 sparse-language
  outputs. Aggregate confidence predicted reference agreement, but the
  language-centered interval crossed zero, so per-output calibration remains
  unconfirmed. Its raw responses and blocked analysis are preserved under
  [`benchmark_results/20260721T211432Z-luna-self-assessment-db6c270a`](benchmark_results/20260721T211432Z-luna-self-assessment-db6c270a).
- [`agentic-translation-harness`](benchmarks/agentic-translation-harness) gives
  one Codex/Luna session a whole three-verse language project. The primary run
  was disrupted by one unrelated-output failure in each arm. Although a
  one-time failure diagnostic put project above static by +8.09 chrF++, raw
  Luna recovered nearly all of that gain when replayed with the project's
  full-corpus search results: project minus replay was only +0.94
  `[-6.84, +6.49]`. Better retrieval, not the agent harness, is the supported
  intervention. The immutable primary, diagnostics, traces, and audits are under
  [`benchmark_results/agentic-translation-harness`](benchmark_results/agentic-translation-harness).
- [`agentic-exploration-instruction`](benchmarks/agentic-exploration-instruction)
  directly tests the stronger explore-before-translating instruction. The
  repaired-panel diagnostic gained +6.90 chrF++ over the standard agent
  `[-0.69, +15.81]` and +3.64 over raw Luna with the same full-corpus retrieval
  `[-0.11, +7.47]`; both intervals narrowly cross zero. Tool use nearly doubled,
  so this is the first promising evidence of an agentic gain beyond few-shot
  retrieval, but it needs fresh-panel confirmation. All primary failures,
  exact retries, traces, and audits are under
  [`benchmark_results/agentic-exploration-instruction`](benchmark_results/agentic-exploration-instruction).
- [`luna-prompt-vs-agent-confirmation`](benchmarks/luna-prompt-vs-agent-confirmation)
  tested the promising exploration result on three fresh shared verses in
  twelve languages: eight sparse, two moderate, and two broad. It did not
  replicate: agent minus prompted was -1.78 chrF++ `[-5.00, +1.54]`, prompted
  won 9/12 language means, and the sparse-only effect was +0.45
  `[-2.76, +3.93]`. Full-corpus prompted Luna remains the default. The raw
  calls, agent traces, automatic retries, and audit are under
  [`benchmark_results/luna-prompt-vs-agent-confirmation`](benchmark_results/luna-prompt-vs-agent-confirmation).
- The Usarufa structured-aid research line tested bare lexical hints,
  masked-context complete-form concordance, source semantic scaffolds,
  second-pass review, coverage gating, cross-aligner HMM filtering, and a
  corpus-induced grammar guide. The lexical/scaffold/review policies failed to
  generalize. A grammar-guide screen initially gained +1.78 chrF++, but its
  preregistered contemporaneous confirmation gained only +0.41
  `[-1.87, +3.03]`, improved 5/10, and included a misleading metric gain. It is
  therefore not confirmed. See
  [`luna-usarufa-grammar-guide-confirmation`](benchmarks/luna-usarufa-grammar-guide-confirmation).
- [`luna-usarufa-charlm-selection`](benchmarks/luna-usarufa-charlm-selection)
  tested a target-only character 5-gram selector after a strong exploratory
  Usarufa result. It failed on twelve fresh candidate trios: -0.29 chrF++
  `[-1.55, +0.87]`, 5/12 wins, and TER 4.11 worse. Excluding one post-hoc
  discovered `missing?` reference leaves the conclusion unchanged at -0.31.
  Target-form conformity is not a reliable source-adequacy selector here.
- [`fable-usarufa-hard-cases`](benchmarks/fable-usarufa-hard-cases) ran exactly
  two post-hoc qualitative Fable calls on hard 20-example Luna prompts. Fable
  was roughly tied with Luna's best draw on Acts 10:12 but repaired the
  Revelation 6:13 structure decisively: 32.07 chrF++ versus Luna's best 22.70.
  The two calls cost $0.0881, about 22x an expected single Luna draw, so this is
  evidence that Fable can escape a severe failure—not an average-quality claim.
- [`luna-gata-masked-contrast`](benchmarks/luna-gata-masked-contrast) tested
  source-only-selected WITH/WITHOUT evidence against both 20 ordinary gold
  examples and an equal-row-count 26-example control. It failed: masked
  contrast was -0.17 chrF++ `[-1.73, +1.38]` versus gold 26, improved only
  4/10 units, cost more prompt tokens, and introduced a major number error in
  manual review. Its 30-call raw run and decision record are preserved under
  [`benchmark_results/20260721T191503Z-luna-gata-masked-contrast-ed73dcda`](benchmark_results/20260721T191503Z-luna-gata-masked-contrast-ed73dcda).
- [`luna-gata-attested-glossary`](benchmarks/luna-gata-attested-glossary)
  distilled those pairs to compact, literally attested target spans and tested
  them against a fresh contemporaneous 20-example baseline. Prompt overhead
  fell to 133 tokens, but quality fell by -1.92 chrF++ `[-5.67, +1.66]` and
  TER worsened. Manual review showed why single-pair attestation is inadequate:
  wrong word senses and context-bound morphology remained. Its induction and
  paired raw evidence are preserved under the corresponding timestamped
  `benchmark_results` directories.
- [`luna-gata-differential-lexicon`](benchmarks/luna-gata-differential-lexicon)
  implemented the stronger leave-one-focus-out idea with repeated WITH rows,
  unique source-matched WITHOUT controls, Unicode-safe target association, and
  ten fresh outcome-blind verses. It still failed: -0.86 chrF++
  `[-4.82, +3.05]`, 5/10 wins, and a correct generic `spirit` signal induced a
  major unclean-to-Holy-Spirit error. This closes explicit automatically mined
  target hints while preserving the reusable aligner and raw evidence.
- [`luna-gata-cycle-selection-diagnostic`](benchmarks/luna-gata-cycle-selection-diagnostic)
  tested reference-free candidate selection through independent Gata'-to-English
  backtranslation. It failed at -0.74 forward chrF++ `[-2.78, +1.02]` versus
  random choice and selected the known Holy-Spirit regression because the
  backtranslator normalized it to “evil spirit.” This rules out naive cycle
  reconstruction as an adequacy check for these memorized Bible passages.
- [`luna-gata-bridge-context`](benchmarks/luna-gata-bridge-context) tested an
  independent same-verse Odia or Hindi translation alongside the final English
  source on ten fresh Gata' verses. Same-script Odia context was actively
  harmful at -3.26 chrF++ `[-6.34, -0.49]` with 2/10 wins; Hindi was neutral at
  -0.33 `[-1.75, +1.09]` with 4/10 wins. Manual review found mild same-script
  anchoring and a cross-edition line-boundary mismatch, so raw bridge context is
  rejected rather than promoted as a semantic aid.
- [`luna-gata-source-window`](benchmarks/luna-gata-source-window) replaced the
  bridge with three preceding and three following English source verses. The
  production-safe window did not leak neighboring translations, but it was
  neutral overall at -0.13 chrF++ `[-2.43, +2.64]` and improved only 4/12
  verses. Large localized gains and losses reject indiscriminate context and
  motivate, at most, an outcome-blind relevance-gated context test.
- [`luna-gata-scene-brief`](benchmarks/luna-gata-scene-brief) isolates
  Autopilot's construe-then-perform step against a one-call span few-shot
  control on eight fresh Gata' spans. Scene brief lost: -3.28 chrF++
  `[-5.19, -1.41]`, 2/8 spans positive, TER worse. The cell-fewshot editor
  control is a secondary arm. Raw calls and construals are under
  [`benchmark_results/20260826T043801Z-luna-gata-scene-brief-33eb3622`](benchmark_results/20260826T043801Z-luna-gata-scene-brief-33eb3622).
- [`luna-scene-brief-panel`](benchmarks/luna-scene-brief-panel) confirms that
  contrast on the sparse eight-language panel with five new shared spans.
  Equal-language scene minus span is -1.12 `[-2.56, -0.05]`; only Usarufa and
  Martu Wangka improve, and both by less than +1. Construe-then-perform is
  rejected as a production default. Evidence is under
  [`benchmark_results/20260826T044353Z-luna-scene-brief-panel-78744a9c`](benchmark_results/20260826T044353Z-luna-scene-brief-panel-78744a9c).
- [`luna-gata-english-paraphrase`](benchmarks/luna-gata-english-paraphrase)
  compared two human same-verse English aids on ten new Gata' verses. A
  conservative FBV alternate failed at -1.27 chrF++ and 3/10 wins. An explicit
  PEV paraphrase gained +2.72 `[-1.49, +6.44]` with 7/10 wins and did not copy
  its explanatory additions, making it the first substantive non-example
  candidate in the Gata' line. It remains unconfirmed because mean TER worsened
  by 0.22, uncertainty is wide, and one output had a stray Bengali character.
- [`luna-gata-english-paraphrase-confirmation`](benchmarks/luna-gata-english-paraphrase-confirmation)
  tested PEV on 30 new verses and rejected it as an always-on policy: -0.19
  chrF++ `[-1.89, +1.45]`, 17/30 wins, TER 1.20 worse, and one PEV-cued
  intensity addition. A post-hoc moderate-expansion subgroup was consistent
  across the screen and confirmation, but it is explicitly not a claim until a
  fresh applicability-gated test succeeds.
- [`luna-gata-moderate-pev-confirmation`](benchmarks/luna-gata-moderate-pev-confirmation)
  supplied that fresh test and rejected the post-hoc gate: -0.86 chrF++
  `[-2.58, +0.70]`, 11/24 wins, and TER 1.27 worse. This closes PEV length-band
  search; the original 14-unit subgroup was a false positive.
- [`luna-gata-reasoning-effort`](benchmarks/luna-gata-reasoning-effort) kept
  Luna's prompt and twenty examples byte-identical while changing only hidden
  reasoning from off to low. Low reasoning failed at -1.50 chrF++
  `[-3.10, +0.05]`, 5/15 wins, and TER 1.52 worse. Only 3/15 treatment calls
  reported nonzero reasoning tokens, and that subset averaged -1.24 chrF++.
  The setting added 37 completion tokens per call without a quality benefit.

### Low-resource multilingual screen

![Model quality at ten examples and matched zero-, three-, and ten-example curves across eight low-resource languages](docs/low-resource-panel.svg)

At ten gold examples, Fable remained the numerical leader at 38.10 chrF++.
Luna averaged 35.75, Terra 35.53, Opus 35.35, Kimi 33.01, Sonnet 29.55, and
Qwen 18.79 across eight languages from eight families. Luna minus Fable was
−2.35 `[-9.81, +5.36]`, so Luna did not clear the quality-incumbent rule.

Luna was by far the least expensive premium challenger: its 24 ten-example
calls cost $0.0519 versus $0.1475 for Terra and $0.7426 for Fable, with no
unusable outputs. Its observed quality was 0.22 points above Terra, but the
paired interval `[-2.87, +3.57]` narrowly missed the predeclared −2 chrF
noninferiority margin. Luna is therefore promising but unresolved rather than a
validated Terra replacement.

For Fable, moving from zero to three examples improved chrF++ by +8.80
`[+0.93, +15.61]`, while ten versus three was essentially flat at −0.17
`[−10.85, +9.26]`. Luna improved by +5.22 `[+1.08, +9.29]` from three to ten,
reinforcing that economical context count is model-specific. The complete Luna
design, exact run evidence, and limitations are in the
[`Luna research record`](benchmarks/low-resource-panel-luna/research.md).

### Luna beyond ten examples

![GPT-5.6 Luna quality and paired effects with 10, 15, and 20 gold examples](docs/luna-cardinality.svg)

On the same 24 verses, Luna averaged 34.87 chrF++ at ten examples, 35.51 at
fifteen, and 38.33 at twenty. The total 20−10 effect was +3.46
`[+0.31, +6.45]`, providing positive evidence that Luna benefits from twenty
examples. However, 15−10 was +0.64 `[-1.95, +3.13]` and 20−15 was +2.82
`[-1.07, +6.62]`; neither adjacent comparison resolved after Holm adjustment.

Accordingly, the predeclared conservative default remains ten, while twenty is
the quality-first candidate for a fresh-language confirmation. Twenty nearly
doubled mean prompt tokens (3,035 vs 1,557), but cost only $0.0234 more than ten
for the 24 calls in this run. The exact result and claim boundary are in the
[`cardinality research record`](benchmarks/low-resource-panel-luna-cardinality/research.md).

### Luna across 20 languages

![MetricX-QE, chrF++, BLEU, and TER scores for the same GPT-5.6 Luna outputs across 20 languages](docs/luna-metric-comparison.svg)

With 20 gold examples, Luna produced 100/100 usable translations across 20
languages, with no wrong-script outputs, truncations, source copies, or
reasoning tokens. Equal-language mean chrF++ was 47.79
`[39.62, 56.75]`. Sparse written-resource languages averaged 34.19, compared
with 57.92 for moderate and 55.79 for broad-resource languages; the tier
pattern is descriptive, not a measure of model training exposure.

No language crossed the frozen failure thresholds. Mandarin initially had the
lowest chrF++ agreement at 20.11, but a post-hoc reference-free MetricX-24-QE
rescore ranked it second of 20 at 2.84 predicted error, behind only French.
Default-tokenizer BLEU and TER ranked Mandarin last at 0.0 and 100.0; changing
only BLEU's tokenizer to Chinese raised the unchanged outputs to 24.91. Thus
BLEU and TER do not solve the single-reference problem and can add severe
tokenization artifacts.

MetricX-QE gives the more credible Mandarin diagnosis because it evaluates the
English source against the candidate without seeing the reference. It remains
unvalidated for several languages in the sparse tier, so those results still
need bilingual human review. The original run cost $0.2727; offline rescoring
made no new Luna calls. The complete design, per-language results, and claim
boundary are in the
[`Luna language-profile research record`](benchmarks/luna-language-profile/research.md).

### Can Luna assess its own translations?

![Luna self-assessment scores compared with held-out translation quality](docs/luna-self-assessment.svg)

Across 40 calls in eight sparse-resource languages, Luna returned a valid
self-assessment schema every time. Its 0–100 score correlated with held-out
chrF++ at Spearman 0.62 `[0.12, 0.89]`; translations flagged for review averaged
28.03 chrF++, compared with 40.52 when unflagged, and the flag caught 7/10
bottom-quartile outputs.

That is a useful broad triage signal, not yet a reliable per-translation
quality estimate. After centering score and chrF++ within each language, the
correlation was 0.36 `[-0.43, 0.79]`, so the preregistered rule did not pass.
Some of the aggregate performance is Luna recognizing which languages are
generally harder. The schema itself caused no measurable quality penalty
(+1.33 chrF++, `[-0.74, +3.96]`). The exact contract, raw outputs, mismatch
inspection, and follow-up recommendation are in the
[`Luna self-assessment result`](benchmarks/luna-self-assessment/result.md).

## Agent scaffolding versus few-shot prompting

### Bottom line

Across this research line, an agent scaffold has **not yet demonstrated a
reliable general translation-quality advantage** over a strong raw model given
the same retrieved examples. The most convincing early gain disappeared when
we replayed the agent's better retrieval directly through raw Luna. A fresh
twelve-language confirmation then favored prompting. The strongest remaining
lead is a carefully staged Luna agent on sparse-resource languages, but its
confidence interval still crosses zero and its operational footprint is much
larger.

The practical default is therefore:

1. retrieve from the full masked parallel corpus;
2. put the best examples directly in the model's prompt; and
3. use an agent only as an experimental fallback, not as the default
   translation path.

“Agent” here means one isolated Codex project per language and translation
batch. The model could read the English corpus, a target corpus with evaluation
lines redacted, verse references, and the same BranchingBM25 search tool used
by the benchmark. It also had ordinary local shell and code tools. Depending on
the experiment, it translated three verses after searching, inspecting passage
context and concordances, writing an evidence file, or reviewing an existing
draft. Web access, external network access, memories, plugins, and delegation
were disabled. Held-out target references were never available to the agent.
This synthesis covers those tool-using project agents. Source-only semantic
decompositions, alignment hints, lexical aids, and MBR candidate selection are
separate prompt or decoding methods and are not counted as agent scaffolds here.
Autopilot's fixed construe-then-perform graph is also separate; the Gata'
screen and sparse-panel confirmation rejected it against a same-span few-shot
call.

### The complete result ladder

The table distinguishes preregistered results from labeled post-hoc diagnostics.
All effects are treatment minus comparator in equal-language mean chrF++ with
95% bootstrap intervals.

| Experiment | Agent treatment and comparator | Effect | What it established |
|---|---|---:|---|
| Static Codex control | Luna in Codex with stored top ten vs raw Luna with the same stored top ten | -0.10 `[-2.45, +2.13]`* | Batching inside Codex did not itself improve translation. |
| Searchable project | Codex/Luna with full-corpus search vs raw Luna with the older stored retrieval pool | +8.00 `[-0.12, +15.79]`* | Initially looked strong, but changed both the harness and retrieval pool. |
| Retrieval replay | Searchable Codex/Luna vs raw Luna given the agent retriever's exact full-corpus top ten | +0.94 `[-6.84, +6.49]`* | Raw Luna recovered almost all of the gain. Better retrieval—not agency—was the demonstrated improvement. |
| Deliberate exploration | Required passage, parallel, concordance, and semantic checks vs ordinary project exploration | +6.90 `[-0.69, +15.81]`* | More explicit instructions changed tool behavior and produced a promising reused-panel diagnostic. |
| Deliberate agent vs prompt | Explore-first Codex/Luna vs raw Luna with full-corpus top ten | +3.64 `[-0.11, +7.47]`* | Promising, but post-hoc and not independently confirmed. |
| Fresh Luna confirmation | Explore-first Codex/Luna vs prompted Luna on 36 fresh translations | **-1.78 `[-5.00, +1.54]`** | The earlier apparent gain did not replicate; prompted Luna won 9/12 language means. |
| Preloaded staged Luna | Exact top ten at launch, gated research turn, then same-session translation vs prompted Luna | **+1.80 `[-1.72, +5.74]`** | Best overall lead, but inconclusive. Sparse languages were +2.98 `[-0.52, +6.84]`. |
| Preloaded staged Terra | Same staged scaffold with Terra vs prompted Terra | **+0.16 `[-3.32, +3.72]`** | A larger model did not receive a larger agent benefit. |
| Conservative Terra post-edit | Corpus agent reviewing the exact draft vs original prompted Terra | **0.00 `[0.00, 0.00]`** | Draft awareness became complete inaction: 36/36 drafts were retained. |
| Mandatory Terra post-edit | Corpus agent required to revise every draft vs original prompted Terra | **-0.49 `[-3.06, +2.06]`** | Breaking the anchoring did not help: 22/36 edits reduced reference agreement. |
| Agent research within mandatory editing | Forced corpus agent vs forced no-tools reviewer | **+0.01 `[-1.89, +1.65]`** | Full-corpus exploration did not rescue forced post-editing. |
| Gata' scene brief | Construe-then-perform vs one few-shot call over the same three-verse span | **-3.28 `[-5.19, -1.41]`** | Autopilot's scene step lost to just seeing the span. |
| Sparse-panel scene brief | Same isolated contrast on eight languages and five fresh shared spans | **-1.12 `[-2.56, -0.05]`** | 2/8 languages improved. Construe-then-perform is rejected. |

`*` These values come from the frozen one-time failure-replacement diagnostic,
not the original intent-to-treat estimate. The original project benchmark had
one unrelated-output session in each arm; the deliberate-instruction benchmark
also had opposite-arm infrastructure failures. Both primary analyses preserve
those failures: project minus static was +3.70 `[-12.26, +18.49]`, and
deliberate minus standard was +7.26 `[-19.01, +31.05]`. They are retained in
the linked research records rather than silently replaced.

### 1. The first “agent win” was mostly retrieval

![Codex project-level agentic translation benchmark](docs/agentic-translation-harness.svg)

The first project benchmark used 24 held-out translations in eight languages.
Its static Codex arm received the ten examples from the earlier 600-row
approved pool. Its project arm could search the entire masked target corpus.
After the two prespecified diagnostic reruns, the searchable project scored
43.75 chrF++, compared with 35.65 for static Codex and 35.75 for stored-prompt
raw Luna.

That was not a clean agent effect. The project and stored prompt shared fewer
than one of ten examples per verse on average. When raw Luna received the exact
full-corpus examples found by the project search, it reached 42.81. Full-corpus
retrieval improved on stored retrieval by +7.06 `[+1.05, +14.65]`; the remaining
project-minus-replay difference was only +0.94 `[-6.84, +6.49]`.

This was the most important correction in the research line: **never compare an
agent with better evidence access against a prompt with weaker retrieval and
call the difference “agency.”** See the
[`project-agent result`](benchmarks/agentic-translation-harness/result.md).

### 2. Better exploration instructions changed behavior, not yet the conclusion

The next harness required the agent to search all tasks, inspect immediate
passage context and likely biblical parallels, use the target corpus as a
concordance, reconcile evidence across the batch, check semantic roles, and
write an auditable evidence record before translating. On the repaired reused
panel, deliberate exploration scored +6.90 over the standard agent and +3.64
over raw full-corpus Luna. It also increased completed tool calls from 3.4 to
6.6 per project.

That was a worthwhile lead, but it was a post-hoc diagnostic on an exposed
panel. A preregistered confirmation used three new verses across twelve
languages from twelve families: eight sparse, two moderate, and two broad.
Prompted Luna scored 49.91 versus 48.12 for the agent, an effect of -1.78
`[-5.00, +1.54]`. Prompting won nine language means. The eight sparse languages
were essentially tied at +0.45 `[-2.76, +3.93]`.

The treatment manipulation definitely worked: all required searches and
evidence records were present, and the agent averaged 7.2 tools. It simply did
not improve the average output. See the
[`instruction experiment`](benchmarks/agentic-exploration-instruction/result.md)
and [`fresh confirmation`](benchmarks/luna-prompt-vs-agent-confirmation/result.md).

### 3. Preloading the exact few-shot evidence was the fairest agent test

![Preloaded staged Luna agent follow-up](docs/luna-preloaded-staged-agent.svg)

The fresh confirmation revealed another design weakness: raw Luna saw its top
ten immediately, while the agent had to decide to retrieve them. The corrected
scaffold placed the comparator's exact 30 ordered example pairs—ten for each of
three tasks—in the initial agent prompt. It then mechanically separated the
workflow into two turns:

1. research with the full masked corpus and write `.runner/evidence.json`; and
2. only after that gate passed, resume the same session and request the three
   translations.

This is the cleanest test of “strong few-shot prompt plus additional agentic
research.” With Luna it produced +1.80 `[-1.72, +5.74]`, with 8/12 language
means favoring the agent. Seven of eight sparse languages improved, for +2.98
`[-0.52, +6.84]`. That pattern justifies a larger fresh sparse-language
replication, but it does not establish a general gain because both intervals
cross zero. See the
[`preloaded staged Luna result`](benchmarks/luna-prompt-vs-agent-confirmation/preloaded_staged_result.md).

### 4. Terra did not amplify the harness effect

![Luna and Terra staged-agent comparison](docs/terra-luna-agent-interaction.svg)

We repeated the exact staged design with GPT-5.6 Terra while holding the panel,
ordered examples, tools, prompts, gate, reasoning setting, and analysis fixed.
Prompted Terra started above prompted Luna, 51.54 versus 49.91, but staged Terra
finished at 51.70 for only +0.16 `[-3.32, +3.72]`. The Terra-minus-Luna
interaction in agent gain was -1.64 `[-6.46, +2.66]`, not evidence that larger
models benefit more from the harness.

Terra's sparse slice was +2.04 `[-2.31, +6.34]`, again suggestive but
heterogeneous and inconclusive. See the
[`staged Terra result`](benchmarks/luna-prompt-vs-agent-confirmation/terra_staged_result.md).

### 5. Draft-aware agents exposed an anchoring tradeoff

![Conservative Terra post-edit result](docs/terra-conservative-postedit.svg)

The independent staged agents sometimes replaced reasonable drafts with
different wording that scored worse against a single reference. We therefore
gave Terra the exact existing draft and top ten at the final turn and instructed
it to change only a concrete, source- and corpus-supported defect. A no-tools
Terra reviewer served as the control.

Both systems kept every draft byte-for-byte. Original, no-tools review, and
corpus-agent review all scored 51.54. The agent generated semantic checks and
cited corpus lines, but recorded 36 `keep` and zero `revise` decisions. The
conservative policy eliminated regressions by eliminating all revisions. See
the [`conservative post-edit result`](benchmarks/terra-conservative-postedit/result.md).

The opposite instruction—every draft is guaranteed imperfect and must be
changed—broke that anchoring but did not help. The corpus agent revised all 36
drafts and scored -0.49 `[-3.06, +2.06]` versus the originals; 14 edits improved
chrF++ and 22 harmed it. A forced no-tools reviewer was nearly identical at
-0.50 `[-2.36, +1.52]`; the corpus-agent-minus-review effect was +0.01
`[-1.89, +1.65]`. One raw Martu Wangka item still resisted five mandatory-edit
prompts, which is recorded as treatment noncompliance rather than hidden. See
the [`mandatory-revision result`](benchmarks/terra-conservative-postedit/forced_result.md).

![Mandatory Terra revision result](docs/terra-forced-postedit.svg)

Together, the post-edit experiments show a real tension:

- “presume the draft is correct” anchors the model into doing nothing;
- “the draft is wrong, so change it” pressures the model into unsupported
  edits; and
- corpus exploration alone did not distinguish good edits from bad ones.

The best next design is a separated critic and judge. The critic must construct
one minimal, evidence-backed challenger for every draft. A separate judge may
then keep the original or select the challenger. This forces defect discovery
without forcing the final translation to change.

### Operational cost and reliability

The agent runs were not failures of tool use. The accepted full runs covered
every required retrieval line, wrote valid evidence, and passed leak, mutation,
and command-policy audits. The difference is operational scale:

| System | Work unit | Mean reported input tokens | Mean tools | Mean latency | Paid comparator cost |
|---|---|---:|---:|---:|---:|
| Prompted Luna | One verse | 1,377 | — | — | $0.0691 / 36 calls |
| Fresh explore-first Luna | Three-verse language project | 189,113 | 7.2 | 87.2 s | Codex run unmetered |
| Preloaded staged Luna | Three-verse language project | 370,240 | 8.25 | 72.6 s | Codex run unmetered |
| Prompted Terra | One verse | 1,377 | — | — | $0.17072 / 36 calls |
| Preloaded staged Terra | Three-verse language project | 410,170 | 8.92 | 91.5 s | Codex run unmetered |
| Conservative Terra agent | Three-verse language project | 261,575 | 6.83 | 62.2 s | Codex run unmetered |
| Mandatory-edit Terra agent | Three-verse language project | 336,518 | 7.58 | 67.3 s | Codex run unmetered |

The Codex-app sessions had no incremental model charge under this test setup,
so this table does not claim that agents are universally free or assign them a
dollar cost. It does show roughly 46–100 times as many reported input tokens per
three translations as three raw prompted calls, plus about a minute of latency
per language project. Any future quality gain needs to justify that overhead.

### Scientific conclusions and production recommendation

1. **Retrieval is the strongest proven intervention.** Full-corpus examples
   produced a clear gain, and raw Luna could exploit them without an agent.
2. **Harnessing alone is not enough.** Static Codex reproduced raw prompting;
   ordinary search and stronger exploration both lacked a replicated general
   advantage.
3. **Evidence must be held exactly constant.** The preloaded staged design is
   the correct comparator because it gives the agent the raw prompt's exact
   examples before allowing additional research.
4. **Behavioral compliance is not translation improvement.** More searches,
   evidence files, staged turns, and mandatory revisions all changed agent
   behavior; none alone proved better output.
5. **The sparse-language lead remains open.** Preloaded staged Luna gained
   +2.98 on eight sparse languages, but the interval crossed zero and the
   pattern needs a larger fresh replication with no further prompt tuning.
6. **Single-reference metrics are only a screen.** French, Japanese, and Martu
   Wangka examples show that chrF++ can penalize plausible paraphrases or reward
   reference imitation. The largest disagreements require blinded bilingual
   accept/revise judgments.

For production today, use **raw Luna or Terra with deterministic full-corpus
few-shot retrieval**. If agent research continues, freeze the preloaded staged
scaffold, test it on more fresh sparse-resource languages, add bilingual human
review, meter actual agent cost, and preregister any fallback trigger. Do not
select languages or verses from the outcomes above and call that confirmation.

## Run artifacts

Every run receives an immutable directory:

```text
runs/20260720T120000Z-prompt-ab-a1b2c3d4/
├── manifest.json   # plan, corpus hashes, selections, validation, signatures
├── trials.jsonl    # prompt, raw response, parsed output, usage, metrics
├── summary.json    # arm means and paired inference
└── report.md       # concise decision-oriented report
```

`runs/index.sqlite3` indexes completed and interrupted runs. A crash can be
resumed only when the trial signature still matches:

```bash
ebiblebench run benchmarks/prompt-ab \
  --resume runs/20260720T120000Z-prompt-ab-a1b2c3d4 --yes
```

Failed calls that exhaust retries remain in the intent-to-treat analysis as
empty translations. Provider-restricted or successful-output results belong in
explicit sensitivity analyses, not silent replacements for the primary result.

## Agent skill

The installable skill is in
[`skills/benchmark-ebible-translations`](skills/benchmark-ebible-translations).
Its workflow is:

1. clarify the decision and estimand;
2. inspect related stored evidence;
3. scaffold or adapt the nearest benchmark pattern;
4. freeze and validate all prompts offline;
5. estimate and obtain approval for paid calls;
6. run smoke and complete experiments separately;
7. interpret effect sizes against predeclared practical thresholds;
8. append the durable decision to `research.md`.

Install or link that directory into your Codex skills directory when you want
the conversational factory workflow available across projects.

## Development

```bash
python -m unittest discover -s tests -v
python /path/to/skill-creator/scripts/quick_validate.py \
  skills/benchmark-ebible-translations
python -m build
```

The first release intentionally keeps the extension contract small. Add library
features only when at least two benchmarks need them; otherwise keep the novel
logic local to its benchmark module.
