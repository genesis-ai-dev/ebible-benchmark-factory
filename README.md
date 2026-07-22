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
  inference guardrails.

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

### Does a project-level translation agent help?

![Codex project-level agentic translation benchmark](docs/agentic-translation-harness.svg)

On the same 24 low-resource translations, the one-time failure-replacement
diagnostic scored searchable Codex/Luna at 43.75 chrF++, static Codex/Luna at
35.65, and stored raw Luna at 35.75. However, raw Luna reached 42.81 when given
the full-corpus retriever's exact ten examples. Retrieval replay minus stored
raw was +7.06 `[+1.05, +14.65]`; project agent minus replay was only +0.94
`[-6.84, +6.49]`. The apparent agentic gain is therefore explained by the
stronger evidence pool, not by a demonstrated harness effect.

The preregistered intent-to-treat result remains +3.70
`[-12.26, +18.49]` because one session in each arm returned obviously unrelated
payloads and was scored as zero. Both exact one-time reruns succeeded. The full
distinction, security boundary, retrieval confound, and properly matched next
experiment are in
the [`agentic translation result`](benchmarks/agentic-translation-harness/result.md).

### Does forcing the agent to explore first help?

![Fresh prompted-versus-agent confirmation](docs/luna-prompt-vs-agent-confirmation.svg)

Not reliably. The initial reused-verse diagnostic suggested +3.64 chrF++ for
deliberate exploration over raw Luna with matching retrieval
`[-0.11, +7.47]`. A preregistered confirmation then tested three fresh shared
verses in twelve languages—eight sparse-resource, two moderate, and two broad.
It did not replicate the gain.

Prompted Luna scored 49.91 chrF++ versus 48.12 for the explore-first agent.
Agent minus prompted was -1.78 `[-5.00, +1.54]`, and prompted won nine of
twelve language means. Among the eight sparse-resource languages alone, the
systems were effectively tied at +0.45 `[-2.76, +3.93]`. All agent sessions
completed, all required searches and evidence records were present, and there
were no leakage or policy violations, so shallow tool use does not explain the
null.

The agent averaged 7.2 completed tools and 189k reported input tokens per
three-verse project; the 36 prompted calls cost $0.0691 total. Full-corpus
prompted Luna is therefore the default. The heterogeneous Vwanji and Tzotzil
gains may motivate a prospectively gated fallback, but no reliable trigger is
known. See the
[`fresh confirmation result`](benchmarks/luna-prompt-vs-agent-confirmation/result.md).

### What if the agent receives the top ten immediately, then must go beyond it?

![Preloaded staged Luna agent follow-up](docs/luna-preloaded-staged-agent.svg)

This corrected design produced a promising but inconclusive gain. The exact
same top-ten pairs used by prompted Luna were placed directly in the agent's
launch prompt. The harness then required a tool-based research turn and resumed
that same session for structured translation only after its evidence file
existed.

The staged agent scored 51.70 chrF++ versus 49.91 for prompted Luna: +1.80
`[-1.72, +5.74]`, with eight of twelve language means favoring the agent. Among
the eight sparse-resource languages, seven improved and the mean effect was
+2.98 `[-0.52, +6.84]`. This is enough to motivate a larger sparse-focused
replication, but not enough to claim a reliable general gain or justify the
agent's roughly 370k reported input tokens per three-verse project. See the
[`preloaded staged result`](benchmarks/luna-prompt-vs-agent-confirmation/preloaded_staged_result.md).

### Does Terra gain more from the same agent harness?

![Luna and Terra staged-agent comparison](docs/terra-luna-agent-interaction.svg)

No. On the same 36 translations, prompted Terra scored 51.54 chrF++ and the
staged Terra agent scored 51.70: +0.16 `[-3.32, +3.72]`. Luna's corresponding
gain was +1.80 `[-1.72, +5.74]`; the preregistered Terra-minus-Luna interaction
was -1.64 `[-6.46, +2.66]`. Terra therefore did not show a larger benefit from
agentic research. The full Terra run passed every evidence, search, leakage,
mutation, and policy audit. Its 36 raw calls cost $0.17072; the Codex-app agent
sessions had no incremental model charge under the test setup. See the
[`Terra staged result`](benchmarks/luna-prompt-vs-agent-confirmation/terra_staged_result.md).

### Can conservative draft-aware post-editing unlock the agent gain?

![Conservative Terra post-edit result](docs/terra-conservative-postedit.svg)

Not by itself. The no-tools reviewer and full-corpus Terra agent both retained
all 36 frozen drafts byte-for-byte, so all three systems scored 51.54 chrF++.
The draft-aware prompt eliminated the regressions seen under independent
regeneration, but its strong “presumptively correct” framing anchored both
reviewers into making zero revisions. This points toward a separate adversarial
critic that must construct a minimal challenger, followed by a conservative
judge that may still keep the draft. See the
[`conservative post-edit result`](benchmarks/terra-conservative-postedit/result.md).

### What if every draft is guaranteed imperfect and must be changed?

![Mandatory Terra revision result](docs/terra-forced-postedit.svg)

That breaks the anchoring, but it does not improve measured quality. The forced
raw reviewer changed 35/36 drafts and scored -0.50 chrF++
`[-2.36, +1.52]` versus the originals. The gated corpus agent changed all 36
and scored -0.49 `[-3.06, +2.06]`. The agent-minus-raw assignment effect was
only +0.01 `[-1.89, +1.65]`; both systems harmed reference agreement on 22 of
36 items. One raw Martu Wangka item resisted five mandatory-edit prompts, so
the full raw arm missed its compliance gate; the unchanged provider output is
retained transparently in the assignment analysis. See the
[`mandatory-revision result`](benchmarks/terra-conservative-postedit/forced_result.md).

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
