"""Model-only Fable extension over frozen Gata' judge prompts."""

from __future__ import annotations

import json
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.models import Message, TrialSpec


MODEL_ID = "anthropic/claude-fable-5"
PARENT_MODEL_ID = "openai/gpt-5.6-luna"


def _load_parent_rows(plan: dict) -> list[dict]:
    parent = plan["prompt_parent"]
    path = (Path(__file__).parent / parent["trials_file"]).resolve()
    if file_sha256(path) != parent["trials_sha256"]:
        raise ValueError("Frozen Luna judge prompts changed")
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(rows) != 10 or any(row["model"] != PARENT_MODEL_ID for row in rows):
        raise ValueError("Prompt parent must be the complete ten-call Luna judge run")
    if any(row["completion"]["error"] for row in rows):
        raise ValueError("Prompt parent contains failed calls")
    return rows


def build_trials(context):
    plan = context.plan.data
    execution = plan["execution"]
    if execution["model"] != MODEL_ID or execution.get("reasoning_effort") != "low":
        raise ValueError("Screen requires exact Fable at its lowest supported effort")
    if execution.get("temperature") is not None:
        raise ValueError("Temperature must be omitted")

    rows = _load_parent_rows(plan)
    by_target = {int(row["metadata"]["target_index"]): row for row in rows}
    if len(context.units) != 10 or set(by_target) != {
        unit.target_index for unit in context.units
    }:
        raise ValueError("Fable screen and frozen Luna judge units differ")

    trials = []
    for unit in context.units:
        row = by_target[unit.target_index]
        record = context.corpus.record(unit.target_index)
        if (
            row["source_text"] != record.source
            or row["reference_text"] != record.target
            or row["line_number"] != record.line_number
        ):
            raise ValueError(f"Corpus record changed for {unit.unit_id}")
        metadata = dict(row["metadata"])
        metadata.update(
            {
                "judge_model_key": "fable",
                "judge_model_label": "Claude Fable 5",
                "prompt_parent_run_id": plan["prompt_parent"]["run_id"],
                "prompt_parent_trial_id": row["trial_id"],
                "prompt_parent_hash": row["prompt_hash"],
                "prompt_parent_trials_sha256": plan["prompt_parent"][
                    "trials_sha256"
                ],
                "model_only_extension": True,
            }
        )
        trial = TrialSpec(
            trial_id=f"fable_source_grounded_judge|{unit.unit_id}",
            unit_id=unit.unit_id,
            arm="fable_source_grounded_judge",
            model=MODEL_ID,
            messages=tuple(Message(**message) for message in row["messages"]),
            source_text=row["source_text"],
            reference_text=row["reference_text"],
            line_number=row["line_number"],
            output_tag=row["output_tag"],
            require_output_tag=bool(row["require_output_tag"]),
            temperature=None,
            max_tokens=int(execution["max_tokens"]),
            reasoning_effort="low",
            metadata=metadata,
        )
        if trial.prompt_hash != row["prompt_hash"]:
            raise ValueError(f"Judge prompt changed for {unit.unit_id}")
        if trial.reference_text in trial.messages[1].content:
            raise ValueError(f"Gold target leaked for {unit.unit_id}")
        trials.append(trial)

    if len(trials) != 10:
        raise ValueError(f"Expected ten Fable judge calls; got {len(trials)}")
    return trials
