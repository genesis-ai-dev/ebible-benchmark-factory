"""Scaffold a new benchmark that conforms to the factory contract."""

from __future__ import annotations

import re
from pathlib import Path

from .storage import safe_slug


PLAN_TEMPLATE = """schema_version: 1
name: {slug}
question: "{question}"
decision: "Describe the production or research decision this result will change."
hypothesis: "State the expected direction before inspecting results."
baseline_arm: baseline
primary_metric: chrf
practical_effect_chrf: 2.0

corpus:
  source_file: "${{EBIBLE_CORPUS_DIR}}/eng-engULB.txt"
  target_file: "${{EBIBLE_CORPUS_DIR}}/swh-swhulb.txt"
  verse_reference_file: "${{EBIBLE_CORPUS_DIR}}/vref.txt"

languages:
  source: English
  target: Swahili

sampling:
  sample_size: 100
  approved_pool_size: 619
  seed: 7
  evaluation_seed: 211
  history_length: 0
  minimum_source_words: 4

retrieval:
  strategy: branching
  examples: 10
  coverage_weight: 0.5

execution:
  model: anthropic/claude-sonnet-4.6
  reasoning_effort: none
  temperature: 0.0
  max_tokens: 500
  workers: 8
  retries: 4

inference:
  bootstrap_samples: 20000
  confirmation_required: true
"""


BENCHMARK_TEMPLATE = '''"""Generated paired benchmark: {slug}.

Edit only the arm definitions or replace build_trials for a custom design.
Keep target selection, scoring, execution, and storage in the factory library.
"""

from ebiblebench.builders import TranslationArm, build_translation_trials


ARMS = (
    TranslationArm(
        name="baseline",
        instruction="",
    ),
    TranslationArm(
        name="treatment",
        instruction="TODO: Describe the exact prompting technique under test.",
    ),
)


def build_trials(context):
    return build_translation_trials(context, ARMS)
'''


RESEARCH_TEMPLATE = """# Research contract: {title}

## Decision

Describe the concrete decision this result will change.

## Estimand

Primary estimand: paired mean sentence chrF++ difference, treatment minus baseline.

## Design

- Freeze one approved retrieval pool and one held-out evaluation set before calls.
- Pair every arm on the same source verses.
- Change only the intended treatment between arms.
- Score failed calls as empty in the intent-to-treat analysis.

## Promotion rule

Write the minimum effect, non-inferiority margin, or equivalence band before running.

## Development and confirmation

Record whether this is exploratory development or a disjoint confirmation run.
"""


def scaffold_benchmark(
    name: str,
    destination: str | Path,
    *,
    question: str | None = None,
) -> Path:
    slug = safe_slug(name)
    root = Path(destination).expanduser().resolve() / slug
    if root.exists():
        raise FileExistsError(f"Benchmark already exists: {root}")
    root.mkdir(parents=True)
    title = re.sub(r"[-_]+", " ", slug).title()
    (root / "plan.yaml").write_text(
        PLAN_TEMPLATE.format(
            slug=slug,
            question=question or f"Does {title.lower()} improve translation quality?",
        ),
        encoding="utf-8",
    )
    (root / "benchmark.py").write_text(
        BENCHMARK_TEMPLATE.format(slug=slug), encoding="utf-8"
    )
    (root / "research.md").write_text(
        RESEARCH_TEMPLATE.format(title=title), encoding="utf-8"
    )
    return root
