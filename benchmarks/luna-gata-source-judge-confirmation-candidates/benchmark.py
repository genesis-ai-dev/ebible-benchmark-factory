"""Outcome-blind Gata' candidate generation for source-judge confirmation."""

from __future__ import annotations

from dataclasses import replace

from ebiblebench.models import TrialSpec
from ebiblebench.prompts import translation_messages
from ebiblebench.retrieval import BranchingBM25


MODEL_ID = "openai/gpt-5.6-luna"


def build_trials(context):
    plan = context.plan.data
    execution = plan["execution"]
    if execution["model"] != MODEL_ID or execution.get("reasoning_effort") != "none":
        raise ValueError("Confirmation requires exact Luna with reasoning disabled")
    if execution.get("temperature") is not None:
        raise ValueError("Temperature must be omitted")
    if len(context.units) != 10 or len(context.approved_pool) != 600:
        raise ValueError("Confirmation requires ten fresh units and 600 approved pairs")

    retrieval = plan["retrieval"]
    retriever = BranchingBM25(
        context.corpus,
        coverage_weight=float(retrieval["coverage_weight"]),
        max_restarts=int(retrieval["max_restarts"]),
    )
    trials = []
    for unit in context.units:
        record = context.corpus.record(unit.target_index)
        examples = retriever.search_by_index(
            unit.target_index,
            int(retrieval["examples"]),
            allowed_indices=context.approved_pool,
        )
        if len(examples) != 20:
            raise ValueError(f"Expected 20 examples for {record.verse_reference}")
        messages = translation_messages(
            corpus=context.corpus,
            target_index=unit.target_index,
            examples=examples,
            source_language="English",
            target_language="Gata' (ISO gaq, Odia script)",
        )
        common = {
            "target_index": unit.target_index,
            "verse_reference": record.verse_reference,
            "example_indices": tuple(example.index for example in examples),
            "retrieved_example_count": len(examples),
            "retrieval_strategy": "branching",
            "language_code": "gaq",
            "language_name": "Gata'",
            "language_family": "Austroasiatic",
            "target_script": "Odia",
            "resource_tier": "sparse",
            "candidate_generation": "three_independent_exact_prompt_draws",
            "planned_selection_method": "source_grounded_balanced_candidate_judge",
        }
        first = TrialSpec(
            trial_id=f"candidate_1|{unit.unit_id}",
            unit_id=unit.unit_id,
            arm="candidate_1",
            model=MODEL_ID,
            messages=messages,
            source_text=record.source,
            reference_text=record.target,
            line_number=record.line_number,
            temperature=None,
            max_tokens=int(execution["max_tokens"]),
            reasoning_effort="none",
            metadata={**common, "candidate_number": 1},
        )
        trials.extend(
            [
                first,
                replace(
                    first,
                    trial_id=f"candidate_2|{unit.unit_id}",
                    arm="candidate_2",
                    metadata={**common, "candidate_number": 2},
                ),
                replace(
                    first,
                    trial_id=f"candidate_3|{unit.unit_id}",
                    arm="candidate_3",
                    metadata={**common, "candidate_number": 3},
                ),
            ]
        )
    if len(trials) != 30:
        raise ValueError(f"Expected thirty candidate calls; got {len(trials)}")
    return trials
