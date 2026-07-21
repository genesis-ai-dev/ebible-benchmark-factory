"""Fresh Luna candidate generation for target-only character-LM selection."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.models import TrialSpec
from ebiblebench.prompts import translation_messages
from ebiblebench.retrieval import BranchingBM25


MODEL_ID = "openai/gpt-5.6-luna"


def _load_checked(plan: dict, name: str):
    item = plan["frozen_inputs"][name]
    path = (Path(__file__).parent / item["file"]).resolve()
    if file_sha256(path) != item["sha256"]:
        raise ValueError(f"Frozen input changed: {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_trials(context):
    plan = context.plan.data
    execution = plan["execution"]
    if execution["model"] != MODEL_ID or execution.get("reasoning_effort") != "none":
        raise ValueError("Confirmation requires exact Luna with reasoning disabled")
    if execution.get("temperature") is not None:
        raise ValueError("Temperature must be omitted")
    if len(context.units) != 12 or len(context.approved_pool) != 600:
        raise ValueError("Confirmation requires twelve fresh units and 600 approved pairs")
    _load_checked(plan, "selection_manifest")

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
            target_language="Usarufa (ISO usa, Latin script)",
        )
        common = {
            "target_index": unit.target_index,
            "verse_reference": record.verse_reference,
            "example_indices": [example.index for example in examples],
            "retrieved_example_count": len(examples),
            "retrieval_strategy": "branching",
            "language_code": "usa",
            "language_name": "Usarufa",
            "candidate_generation": "three_independent_exact_prompt_draws",
            "planned_selection_method": "approved_target_character_5gram",
            "fresh_outcome_blind_unit": True,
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
    if len(trials) != 36:
        raise ValueError(f"Expected thirty-six candidate calls; got {len(trials)}")
    return trials
