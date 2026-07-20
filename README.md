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

### Gold example-count curve

![Mean chrF++ by number of retrieved gold examples](docs/context-cardinality-curve.svg)

Ten examples captured 82% of the observed zero-to-50 quality gain with 21% of
the 50-example prompt tokens. Fifty remained +2.03 chrF++ better than ten (95%
CI `[+0.83, +3.16]`), so ten is the cost-efficient knee rather than a proven
quality plateau. See the full
[`context-cardinality` research contract](benchmarks/context-cardinality/research.md).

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
