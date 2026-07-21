"""Paired isolation test of frozen source-only semantic scaffolds."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.models import Message, TrialSpec


MODEL_ID = "openai/gpt-5.6-luna"
FINAL_SOURCE_MARKER = "Translate this next source verse:\n"


def _load_parent_baselines(plan: dict) -> dict[int, dict]:
    parent = plan["prompt_parent"]
    path = (Path(__file__).parent / parent["trials_file"]).resolve()
    if file_sha256(path) != parent["trials_sha256"]:
        raise ValueError("Frozen parent prompts changed")
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    selected = {
        int(row["metadata"]["target_index"]): row
        for row in rows
        if row["arm"] == "baseline"
    }
    if len(selected) != 10 or any(row["completion"]["error"] for row in selected.values()):
        raise ValueError("Prompt parent must contain ten successful baseline rows")
    return selected


def _load_scaffolds(plan: dict) -> dict[int, str]:
    frozen = plan["semantic_scaffold"]
    path = (Path(__file__).parent / frozen["file"]).resolve()
    if file_sha256(path) != frozen["sha256"]:
        raise ValueError("Frozen semantic scaffold file changed")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("model") != frozen["generation_model"]:
        raise ValueError("Unexpected scaffold generation model")
    rows = payload.get("rows", [])
    if any(row.get("reasoning_tokens") for row in rows):
        raise ValueError("Scaffold generation unexpectedly used reasoning")
    return {int(row["target_index"]): str(row["scaffold"]) for row in rows}


def _insert_scaffold(
    messages: tuple[Message, ...], scaffold: str
) -> tuple[Message, ...]:
    if len(messages) != 2 or messages[1].role != "user":
        raise ValueError("Unexpected parent message structure")
    user = messages[1]
    if user.content.count(FINAL_SOURCE_MARKER) != 1:
        raise ValueError("Unexpected final-source structure")
    before, final = user.content.split(FINAL_SOURCE_MARKER)
    section = (
        "Source-only semantic scaffold (English meaning aid):\n"
        f"{scaffold}\n"
        "Use this only to disambiguate the final source. Translate the final source "
        "once; do not translate the scaffold as an additional sentence."
    )
    return messages[0], Message(
        "user", f"{before}{section}\n\n{FINAL_SOURCE_MARKER}{final}"
    )


def build_trials(context):
    plan = context.plan.data
    execution = plan["execution"]
    if execution["model"] != MODEL_ID or execution.get("reasoning_effort") != "none":
        raise ValueError("Confirmation requires exact Luna with reasoning disabled")
    if execution.get("temperature") is not None:
        raise ValueError("Temperature must be omitted")
    if len(context.units) != 10 or len(context.approved_pool) != 600:
        raise ValueError("Confirmation requires the frozen ten units and approved pool")

    parents = _load_parent_baselines(plan)
    scaffolds = _load_scaffolds(plan)
    expected = {unit.target_index for unit in context.units}
    if set(parents) != expected or set(scaffolds) != expected:
        raise ValueError("Parent prompts, scaffolds, and confirmation units differ")

    trials = []
    for unit in context.units:
        record = context.corpus.record(unit.target_index)
        parent = parents[unit.target_index]
        if (
            parent["source_text"] != record.source
            or parent["reference_text"] != record.target
            or int(parent["line_number"]) != record.line_number
        ):
            raise ValueError(f"Parent corpus row changed for {record.verse_reference}")
        messages = tuple(
            Message(str(message["role"]), str(message["content"]))
            for message in parent["messages"]
        )
        example_indices = tuple(
            int(index) for index in parent["metadata"]["example_indices"]
        )
        if len(example_indices) != 20 or not set(example_indices).issubset(context.approved_pool):
            raise ValueError("Parent retrieval evidence changed")

        common = {
            "target_index": unit.target_index,
            "verse_reference": record.verse_reference,
            "example_indices": example_indices,
            "retrieved_example_count": len(example_indices),
            "retrieval_strategy": "branching",
            "language_code": "usa",
            "language_name": "Usarufa",
            "prompt_parent_trial_id": parent["trial_id"],
            "prompt_parent_hash": parent["prompt_hash"],
            "scaffold_file_sha256": plan["semantic_scaffold"]["sha256"],
            "confirmation_design": "contemporaneous_randomized_paired",
        }
        baseline = TrialSpec(
            trial_id=f"baseline|{unit.unit_id}",
            unit_id=unit.unit_id,
            arm="baseline",
            model=MODEL_ID,
            messages=messages,
            source_text=record.source,
            reference_text=record.target,
            line_number=record.line_number,
            temperature=None,
            max_tokens=int(execution["max_tokens"]),
            reasoning_effort="none",
            metadata={**common, "aid": "none"},
        )
        if baseline.prompt_hash != parent["prompt_hash"]:
            raise ValueError(f"Baseline prompt changed for {record.verse_reference}")
        trials.extend(
            [
                baseline,
                replace(
                    baseline,
                    trial_id=f"semantic_scaffold|{unit.unit_id}",
                    arm="semantic_scaffold",
                    messages=_insert_scaffold(messages, scaffolds[unit.target_index]),
                    metadata={
                        **common,
                        "aid": "frozen_source_only_semantic_scaffold",
                        "semantic_scaffold": scaffolds[unit.target_index],
                    },
                ),
            ]
        )
    if len(trials) != 20:
        raise ValueError(f"Expected twenty paired calls; got {len(trials)}")
    return trials
