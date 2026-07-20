# Benchmark module contract

## Contents

1. Directory contract
2. Plan schema
3. Python builder API
4. Standard builder
5. Custom experiments
6. Validation metadata

## 1. Directory contract

Every benchmark directory contains:

```text
benchmark-name/
├── plan.yaml       # frozen question, decision, data, execution, inference
├── benchmark.py    # build_trials(context)
└── research.md     # preregistration, then result and decision
```

Do not place credentials in these files.

## 2. Plan schema

Required top-level fields are `schema_version`, `name`, `question`, `decision`,
`baseline_arm`, `primary_metric`, `corpus`, `sampling`, and `execution`.

Use zero-based corpus indices internally. Human-facing `line_number` values are
one-based. Define `approved_pool_size` explicitly rather than deriving it from
the evaluation set. Set `history_length` to zero for isolated verses or a
positive number for contiguous passage windows.

For a replication that must reuse a frozen retrieval pool or exclude passages
used by prior work, set `sampling.approved_indices_file` and/or
`sampling.excluded_indices_file` to JSON integer lists relative to `plan.yaml`.
The factory validates the indices, hashes both files into the manifest, and
excludes their union from evaluation sampling.

For a custom multilingual benchmark, `corpus.target_files` may list every
aligned target file in the frozen panel while `corpus.target_file` names the
bootstrap target used by `ExperimentContext`. The factory verifies and hashes
all listed panel files into the manifest. The custom builder remains responsible
for loading each target corpus, proving that approved and evaluation indices are
valid across the full intersection, and encoding the language in `unit_id`.

Set `sampling.evaluation_indices_file` for an isolated-verse replication that
must reuse an exact frozen target set. Its count must equal `sample_size`, it
must not overlap approved or excluded indices, and the file is hashed into the
manifest.

## 3. Python builder API

Export exactly:

```python
def build_trials(context) -> list[TrialSpec]:
    ...
```

`ExperimentContext` provides:

- `context.plan.data`: expanded plan mapping;
- `context.corpus`: aligned `CorpusPair`;
- `context.approved_pool`: frozen allowed example indices;
- `context.units`: paired targets with optional history indices;
- `context.retrieve(unit, count, strategy)`: branching, BM25, or random retrieval;
- `context.manifest_fragment()`: data hashes and frozen selections.

Each `TrialSpec` must provide a unique `trial_id`, shared `unit_id`, arm, model,
messages, final source, held-out reference, parser tag, and metadata.

Set `TrialSpec.reasoning_effort` when a mixed-model benchmark needs different
minimum reasoning policies per model. A trial-level value overrides the run's
`execution.reasoning_effort` without changing the setting for other concurrent
calls. Record the intended policy in benchmark metadata as well.

## 4. Standard builder

Prefer `build_translation_trials` for ordinary prompt, context, model, and
retrieval comparisons:

```python
from ebiblebench.builders import TranslationArm, build_translation_trials

ARMS = (
    TranslationArm(name="baseline"),
    TranslationArm(
        name="treatment",
        instruction="Use the proposed strategy.",
        retrieved_examples=10,
        retrieval_strategy="branching",
        history_mode="gold",
        model="optional/model-override",
    ),
)

def build_trials(context):
    return build_translation_trials(context, ARMS)
```

`history_mode` is `none`, `source`, or `gold`.

## 5. Custom experiments

Build `TrialSpec` objects directly when testing transformed representations,
multi-output parsers, sequential draft accumulation, or another design that the
standard builder cannot express. Reuse the context's frozen units and approved
pool. Put preparation-stage outputs in a separate immutable run or explicitly
record their generation signature.

Do not add special scoring or sampling to a benchmark merely for convenience.
Add it to the library only when it is genuinely reusable and covered by tests.

## 6. Validation metadata

For leakage checks, include:

```python
metadata={
    "target_index": unit.target_index,
    "example_indices": [...],
    "history_indices": [...],
    "retrieval_strategy": "branching",
}
```

Validation requires identical unit IDs across arms, consistent source/reference
pairs, final-source retention, unique trial IDs, and retrieved indices confined
to the approved pool. Exact reference text appearing in a prompt is reported
for inspection because duplicate Bible verses can create legitimate matches.
