"""Contemporaneous paired confirmation of the frozen Usarufa grammar guide."""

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


def _load_guide(plan: dict) -> str:
    frozen = plan["grammar_guide"]
    path = (Path(__file__).parent / frozen["file"]).resolve()
    if file_sha256(path) != frozen["sha256"]:
        raise ValueError("Frozen conservative grammar guide changed")
    return path.read_text(encoding="utf-8").strip()


def _insert_guide(messages: tuple[Message, ...], guide: str) -> tuple[Message, ...]:
    if len(messages) != 2 or messages[1].role != "user":
        raise ValueError("Unexpected parent message structure")
    user = messages[1]
    if user.content.count(FINAL_SOURCE_MARKER) != 1:
        raise ValueError("Unexpected final-source structure")
    before, final = user.content.split(FINAL_SOURCE_MARKER)
    section = (
        "Reusable target-language structure guide (derived only from approved "
        "parallel text):\n"
        f"{guide}\n\n"
        "Apply the guide conservatively. Translate only the unchanged final source "
        "below."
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
    guide = _load_guide(plan)
    if set(parents) != {unit.target_index for unit in context.units}:
        raise ValueError("Parent baseline units differ from confirmation units")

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
            "guide_sha256": plan["grammar_guide"]["sha256"],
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
                    trial_id=f"grammar_guide|{unit.unit_id}",
                    arm="grammar_guide",
                    messages=_insert_guide(messages, guide),
                    metadata={
                        **common,
                        "aid": "frozen_corpus_induced_conservative_grammar_guide",
                    },
                ),
            ]
        )
    if len(trials) != 20:
        raise ValueError(f"Expected twenty paired calls; got {len(trials)}")
    return trials
