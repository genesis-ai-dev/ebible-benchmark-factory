"""Exact frontier-model extension reconstructed from stored parent prompts."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.models import Message, TrialSpec


PARENT_ARMS = {"fable", "sonnet", "qwen"}
MODEL_KEYS = {"opus48", "kimi_k3", "terra56"}
MODEL_IDS = {
    "opus48": "anthropic/claude-opus-4.8",
    "kimi_k3": "moonshotai/kimi-k3",
    "terra56": "openai/gpt-5.6-terra",
}


def _load_parent_rows(plan: dict) -> list[dict]:
    parent = plan["extension_parent"]
    path = (Path(__file__).parent / parent["trials_file"]).resolve()
    if file_sha256(path) != parent["trials_sha256"]:
        raise ValueError("Stored parent trials differ from the frozen extension hash")
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(rows) != 120 or {row["arm"] for row in rows} != PARENT_ARMS:
        raise ValueError("Parent run must contain the original 120-trial model panel")
    return rows


def _representatives(rows: list[dict]) -> list[dict]:
    by_unit: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_unit[row["unit_id"]].append(row)
    if len(by_unit) != 40:
        raise ValueError(f"Expected 40 parent condition units; got {len(by_unit)}")

    representatives = []
    invariant_fields = (
        "messages",
        "source_text",
        "reference_text",
        "line_number",
        "output_tag",
        "require_output_tag",
        "temperature",
        "max_tokens",
        "prompt_hash",
    )
    invariant_metadata = (
        "target_index",
        "verse_reference",
        "example_indices",
        "history_indices",
        "history_mode",
        "retrieval_strategy",
        "retrieved_example_count",
        "retrieval_prefix_sha256",
        "example_target_quality",
        "source_block_id",
        "anchor_for_context_curve",
        "verse_slot_within_language",
        "language_code",
        "language_name",
        "language_family",
        "language_macroarea",
        "target_script",
        "target_file",
        "target_sha256",
        "effective_max_tokens",
        "panel_resource_proxy",
    )
    for unit_id, unit_rows in sorted(by_unit.items()):
        if len(unit_rows) != 3 or {row["arm"] for row in unit_rows} != PARENT_ARMS:
            raise ValueError(f"Parent condition {unit_id} is missing an original arm")
        representative = next(row for row in unit_rows if row["arm"] == "fable")
        for row in unit_rows:
            for field in invariant_fields:
                if row[field] != representative[field]:
                    raise ValueError(f"Parent field {field} differs within {unit_id}")
            for field in invariant_metadata:
                if row["metadata"].get(field) != representative["metadata"].get(field):
                    raise ValueError(
                        f"Parent metadata {field} differs within {unit_id}"
                    )
        representatives.append(representative)
    return representatives


def build_trials(context):
    plan = context.plan.data
    models = list(plan["models"])
    if {model["key"] for model in models} != MODEL_KEYS:
        raise ValueError("The extension must contain exactly the three frozen keys")
    if {model["key"]: model["id"] for model in models} != MODEL_IDS:
        raise ValueError("An exact requested model ID changed")

    parent_rows = _load_parent_rows(plan)
    representatives = _representatives(parent_rows)
    trials = []
    for row in representatives:
        for model in models:
            metadata = dict(row["metadata"])
            metadata.update(
                {
                    "model_key": model["key"],
                    "model_label": model["label"],
                    "model_reasoning_effort": model["reasoning_effort"],
                    "extension_parent_run_id": plan["extension_parent"]["run_id"],
                    "extension_parent_prompt_hash": row["prompt_hash"],
                    "extension_parent_trials_sha256": plan["extension_parent"][
                        "trials_sha256"
                    ],
                }
            )
            trial = TrialSpec(
                trial_id=f"{model['key']}|{row['unit_id']}",
                unit_id=row["unit_id"],
                arm=model["key"],
                model=model["id"],
                messages=tuple(Message(**message) for message in row["messages"]),
                source_text=row["source_text"],
                reference_text=row["reference_text"],
                line_number=row["line_number"],
                output_tag=row["output_tag"],
                require_output_tag=bool(row["require_output_tag"]),
                temperature=None,
                max_tokens=int(row["max_tokens"]),
                reasoning_effort=model["reasoning_effort"],
                metadata=metadata,
            )
            if trial.prompt_hash != row["prompt_hash"]:
                raise ValueError(f"Reconstructed prompt changed for {row['unit_id']}")
            trials.append(trial)

    if len(trials) != 120:
        raise ValueError(f"Expected 120 extension trials; got {len(trials)}")
    return trials
