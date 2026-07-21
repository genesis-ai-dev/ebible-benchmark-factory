"""Paired Usarufa pilot for a second-pass semantic verification workflow."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.models import Message, TrialSpec


MODEL_ID = "openai/gpt-5.6-luna"


def _load_parent_baselines(plan: dict) -> dict[int, dict]:
    parent = plan["extension_parent"]
    path = (Path(__file__).parent / parent["trials_file"]).resolve()
    if file_sha256(path) != parent["trials_sha256"]:
        raise ValueError("Frozen structured-aids evidence changed")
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
    if len(selected) != 5 or any(row["completion"]["error"] for row in selected.values()):
        raise ValueError("Parent run must contain five successful baseline drafts")
    return selected


def _load_scaffolds(plan: dict) -> dict[int, str]:
    config = plan["structured_review"]
    path = (Path(__file__).parent / config["scaffold_file"]).resolve()
    if file_sha256(path) != config["scaffold_sha256"]:
        raise ValueError("Frozen semantic scaffold file changed")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        int(row["target_index"]): str(row["scaffold"])
        for row in payload["rows"]
    }


def _review_messages(
    base_messages: tuple[Message, Message],
    draft: str,
    *,
    scaffold: str | None,
) -> tuple[Message, Message]:
    if "<translation>" in draft or "</translation>" in draft:
        raise ValueError("Frozen draft should contain parsed translation text only")
    sections = [
        "A first-pass Usarufa draft is supplied below for a verification pass.",
    ]
    if scaffold is not None:
        sections.extend(
            [
                "",
                "Source-only semantic checklist:",
                scaffold,
                "Use this checklist only to clarify the final English source; it is "
                "not an additional sentence to translate.",
            ]
        )
    sections.extend(
        [
            "",
            "First-pass Usarufa draft:",
            f"<draft>{draft}</draft>",
            "",
            "Silently compare the draft clause by clause with the final English "
            "source above. Correct wrong senses, omissions, additions, participant "
            "or role mix-ups, negation, quantities, time relations, and malformed "
            "Usarufa. Preserve wording that is already accurate. Return one complete "
            "corrected translation only inside <translation></translation> tags; "
            "provide no explanation.",
        ]
    )
    user = base_messages[1]
    return base_messages[0], Message("user", f"{user.content}\n\n" + "\n".join(sections))


def build_trials(context):
    plan = context.plan.data
    execution = plan["execution"]
    if execution["model"] != MODEL_ID:
        raise ValueError("Pilot is frozen to exact GPT-5.6 Luna")
    if execution.get("reasoning_effort") != "none":
        raise ValueError("Pilot requires reasoning disabled")
    if execution.get("temperature") is not None:
        raise ValueError("Pilot requires temperature omission")
    if len(context.units) != 5 or len(context.approved_pool) != 600:
        raise ValueError("Pilot requires the frozen five verses and 600-pair pool")

    parents = _load_parent_baselines(plan)
    scaffolds = _load_scaffolds(plan)
    if set(parents) != set(scaffolds) or set(parents) != {
        unit.target_index for unit in context.units
    }:
        raise ValueError("Parent drafts, scaffolds, and evaluation units differ")

    trials = []
    for unit in context.units:
        record = context.corpus.record(unit.target_index)
        parent = parents[unit.target_index]
        base_messages = tuple(
            Message(str(message["role"]), str(message["content"]))
            for message in parent["messages"]
        )
        example_indices = [int(index) for index in parent["metadata"]["example_indices"]]
        draft = str(parent["translated_text"])
        base = TrialSpec(
            trial_id=f"baseline_rerun|{unit.unit_id}",
            unit_id=unit.unit_id,
            arm="baseline_rerun",
            model=MODEL_ID,
            messages=base_messages,
            source_text=record.source,
            reference_text=record.target,
            line_number=record.line_number,
            temperature=None,
            max_tokens=int(execution["max_tokens"]),
            reasoning_effort="none",
            metadata={
                "target_index": unit.target_index,
                "verse_reference": record.verse_reference,
                "example_indices": example_indices,
                "retrieved_example_count": len(example_indices),
                "language_code": "usa",
                "language_name": "Usarufa",
                "workflow": "single_pass_baseline_rerun",
                "parent_trial_id": parent["trial_id"],
                "parent_prompt_hash": parent["prompt_hash"],
                "frozen_draft": draft,
                "frozen_draft_chrf": parent["metrics"]["chrf"],
            },
        )
        if base.prompt_hash != parent["prompt_hash"]:
            raise ValueError(f"Baseline prompt changed for {record.verse_reference}")
        trials.extend(
            [
                base,
                replace(
                    base,
                    trial_id=f"blind_review|{unit.unit_id}",
                    arm="blind_review",
                    messages=_review_messages(base_messages, draft, scaffold=None),
                    metadata={**base.metadata, "workflow": "generic_second_pass_review"},
                ),
                replace(
                    base,
                    trial_id=f"structured_review|{unit.unit_id}",
                    arm="structured_review",
                    messages=_review_messages(
                        base_messages,
                        draft,
                        scaffold=scaffolds[unit.target_index],
                    ),
                    metadata={
                        **base.metadata,
                        "workflow": "source_scaffold_second_pass_review",
                        "semantic_scaffold": scaffolds[unit.target_index],
                    },
                ),
            ]
        )
    if len(trials) != 15:
        raise ValueError(f"Expected fifteen paired calls; got {len(trials)}")
    return trials
