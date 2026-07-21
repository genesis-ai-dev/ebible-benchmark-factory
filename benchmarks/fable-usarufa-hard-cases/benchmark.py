"""Two-call Fable inspection on exact hard-case Luna prompts."""

from __future__ import annotations

import json
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.models import Message, TrialSpec


MODEL_ID = "anthropic/claude-fable-5"
TARGET_INDICES = (27339, 30873)


def build_trials(context):
    plan = context.plan.data
    parent = plan["prompt_parent"]
    path = (Path(__file__).parent / parent["trials_file"]).resolve()
    if file_sha256(path) != parent["trials_sha256"]:
        raise ValueError("Frozen Luna prompt parent changed")
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    parents = {
        int(row["metadata"]["target_index"]): row
        for row in rows
        if row["arm"] == "candidate_1"
        and int(row["metadata"]["target_index"]) in TARGET_INDICES
    }
    if tuple(sorted(parents)) != tuple(sorted(TARGET_INDICES)):
        raise ValueError("Could not recover the two frozen Luna prompts")
    execution = plan["execution"]
    if (
        execution["model"] != MODEL_ID
        or execution["reasoning_effort"] != "low"
        or execution.get("temperature") is not None
    ):
        raise ValueError("Fable execution contract changed")
    trials = []
    for unit in context.units:
        parent_row = parents[unit.target_index]
        record = context.corpus.record(unit.target_index)
        if (
            parent_row["source_text"] != record.source
            or parent_row["reference_text"] != record.target
        ):
            raise ValueError("Parent prompt corpus content changed")
        trials.append(
            TrialSpec(
                trial_id=f"fable_20|{unit.unit_id}",
                unit_id=unit.unit_id,
                arm="fable_20",
                model=MODEL_ID,
                messages=tuple(Message(**message) for message in parent_row["messages"]),
                source_text=record.source,
                reference_text=record.target,
                line_number=record.line_number,
                temperature=None,
                max_tokens=int(execution["max_tokens"]),
                reasoning_effort="low",
                metadata={
                    **parent_row["metadata"],
                    "comparison_scope": "two_posthoc_hard_case_inspections",
                    "luna_parent_trial_id": parent_row["trial_id"],
                    "luna_parent_prompt_hash": parent_row["prompt_hash"],
                    "only_model_and_execution_budget_changed": True,
                },
            )
        )
    if len(trials) != 2:
        raise ValueError(f"Expected exactly two Fable calls; got {len(trials)}")
    return trials
