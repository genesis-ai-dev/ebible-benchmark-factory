"""Backtranslate frozen Gata' candidates without exposing their English sources."""

from __future__ import annotations

import json
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.models import Message, TrialSpec


MODEL_ID = "openai/gpt-5.6-luna"
PARENT_MODEL_ID = "openai/gpt-5.6-luna"
FINAL_MARKER = "Backtranslate only this final Gata' candidate:\n"


def _load_parent(plan: dict) -> list[dict]:
    parent = plan["candidate_parent"]
    path = (Path(__file__).parent / parent["trials_file"]).resolve()
    if file_sha256(path) != parent["trials_sha256"]:
        raise ValueError("Frozen candidate parent changed")
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(rows) != 20 or any(row["completion"]["error"] for row in rows):
        raise ValueError("Cycle diagnostic requires 20 usable parent candidates")
    return rows


def _messages(context, row: dict) -> tuple[Message, Message]:
    system = Message(
        "system",
        "You are an expert translator. Translate the final Gata' text (ISO gaq, "
        "Odia script) into English. Relevant approved examples establish "
        "vocabulary and style. Enclose only the English translation in "
        "<translation></translation> tags. Provide no explanation.",
    )
    sections = ["Approved Gata'-to-English translation examples:"]
    for number, index in enumerate(row["metadata"]["example_indices"], 1):
        sections.append(
            f"Example {number}:\n"
            f"Source: {context.corpus.target_lines[index].strip()}\n"
            f"Translation: {context.corpus.source_lines[index].strip()}"
        )
    sections.append(f"{FINAL_MARKER}{row['translated_text']}")
    return system, Message("user", "\n\n".join(sections))


def build_trials(context):
    plan = context.plan.data
    execution = plan["execution"]
    if execution["model"] != MODEL_ID or execution.get("reasoning_effort") != "none":
        raise ValueError("Diagnostic requires exact Luna with reasoning disabled")
    if execution.get("temperature") is not None:
        raise ValueError("Temperature must be omitted")
    parent_rows = _load_parent(plan)
    expected_targets = {unit.target_index for unit in context.units}
    if {int(row["metadata"]["target_index"]) for row in parent_rows} != expected_targets:
        raise ValueError("Parent candidates and diagnostic units differ")
    trials = []
    for row in parent_rows:
        target_index = int(row["metadata"]["target_index"])
        record = context.corpus.record(target_index)
        if (
            row["model"] != PARENT_MODEL_ID
            or row["source_text"] != record.source
            or row["reference_text"] != record.target
        ):
            raise ValueError(f"Parent identity changed: {row['trial_id']}")
        arm = f"backtranslate_{row['arm']}"
        trials.append(
            TrialSpec(
                trial_id=f"{arm}|{row['unit_id']}",
                unit_id=row["unit_id"],
                arm=arm,
                model=MODEL_ID,
                messages=_messages(context, row),
                source_text=row["translated_text"],
                reference_text=row["source_text"],
                line_number=row["line_number"],
                temperature=None,
                max_tokens=int(execution["max_tokens"]),
                reasoning_effort="none",
                metadata={
                    "target_index": target_index,
                    "verse_reference": row["metadata"]["verse_reference"],
                    "language_code": "gaq",
                    "language_name": "Gata'",
                    "stage": "reference_free_cycle_diagnostic",
                    "parent_run_id": plan["candidate_parent"]["run_id"],
                    "parent_trial_id": row["trial_id"],
                    "parent_arm": row["arm"],
                    "parent_prompt_hash": row["prompt_hash"],
                    "parent_candidate": row["translated_text"],
                    "parent_forward_chrf": row["metrics"]["chrf"],
                    "parent_forward_ter": row["metrics"]["ter"],
                    "reverse_example_indices": row["metadata"]["example_indices"],
                    "original_english_in_prompt": False,
                },
            )
        )
    if len(trials) != 20:
        raise ValueError(f"Expected twenty backtranslations; got {len(trials)}")
    return trials
