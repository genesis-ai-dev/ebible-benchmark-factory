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
precise English → Swahili result from being mistaken for multilingual evidence.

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

### Gold example-count curve

![Mean chrF++ by number of retrieved gold examples for Qwen, Sonnet, and Fable](docs/context-cardinality-curve.svg)

For a fair visual comparison, all three lines are recomputed on the exact 25
Fable targets and prompt hashes. Fable's 10-versus-zero point estimate was
+3.06 chrF++, but its deliberately small interval was wide
`[-1.44, +7.26]`; only the accumulated 50-versus-zero contrast clearly resolved
benefit after the planned multiplicity correction, at +4.80
`[+2.04, +7.65]`. No smaller Fable count met the predeclared non-inferiority
rule against 50. Treat this as an exploratory model comparison, not a precise
ranking or cardinality optimum. The original 150-verse Qwen and 50-verse Sonnet
analyses remain their more precise within-model estimates. See the full
[`Qwen`](benchmarks/context-cardinality/research.md) and
[`Sonnet`](benchmarks/context-cardinality-claude/research.md) and
[`Fable`](benchmarks/context-cardinality-fable/research.md) research records.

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
