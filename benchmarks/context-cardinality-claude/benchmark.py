"""Cost-capped Claude replication of the all-gold cardinality curve."""

from __future__ import annotations

import hashlib
import json

from ebiblebench.models import TrialSpec
from ebiblebench.prompts import translation_messages
from ebiblebench.retrieval import BranchingBM25


INSTRUCTION = (
    "Translate only one verse, use fewer than 100 words, and do not repeat phrases."
)


def build_trials(context):
    plan = context.plan.data
    execution = plan["execution"]
    language = plan["languages"]
    retrieval = plan["retrieval"]
    counts = tuple(int(value) for value in retrieval["counts"])
    maximum = int(retrieval["max_examples"])
    if not counts or counts[0] != 0:
        raise ValueError("Retrieval counts must begin with the zero-example baseline")
    if tuple(sorted(set(counts))) != counts:
        raise ValueError("Retrieval counts must be unique and increasing")
    if counts[-1] != maximum:
        raise ValueError("The largest retrieval count must equal max_examples")

    strategy = retrieval["strategy"]
    if strategy != "branching":
        raise ValueError("This benchmark currently requires branching retrieval")
    max_restarts = int(retrieval.get("max_restarts", maximum))
    retriever = BranchingBM25(
        context.corpus,
        coverage_weight=float(retrieval.get("coverage_weight", 0.5)),
        max_restarts=max_restarts,
    )

    trials = []
    for unit in context.units:
        record = context.corpus.record(unit.target_index)
        full_retrieval = retriever.search_by_index(
            unit.target_index,
            maximum,
            allowed_indices=context.approved_pool,
        )
        if len(full_retrieval) != maximum:
            raise ValueError(
                f"Expected {maximum} examples for {unit.unit_id}; "
                f"retrieved {len(full_retrieval)}"
            )
        full_indices = [example.index for example in full_retrieval]
        prefix_hash = hashlib.sha256(
            json.dumps(full_indices, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        for count in counts:
            examples = full_retrieval[:count]
            arm = f"gold_{count:02d}"
            messages = translation_messages(
                corpus=context.corpus,
                target_index=unit.target_index,
                examples=examples,
                instruction=INSTRUCTION,
                source_language=language["source"],
                target_language=language["target"],
            )
            trials.append(
                TrialSpec(
                    trial_id=f"{arm}|{unit.unit_id}",
                    unit_id=unit.unit_id,
                    arm=arm,
                    model=str(execution["model"]),
                    messages=messages,
                    source_text=record.source,
                    reference_text=record.target,
                    line_number=record.line_number,
                    temperature=float(execution.get("temperature", 0.0)),
                    max_tokens=int(execution.get("max_tokens", 500)),
                    metadata={
                        "target_index": unit.target_index,
                        "verse_reference": record.verse_reference,
                        "example_indices": full_indices[:count],
                        "history_indices": [],
                        "history_mode": "none",
                        "retrieval_strategy": strategy,
                        "retrieval_max_restarts": max_restarts,
                        "retrieved_example_count": count,
                        "retrieval_prefix_sha256": prefix_hash,
                        "example_target_quality": "gold corpus reference",
                    },
                )
            )
    return trials
