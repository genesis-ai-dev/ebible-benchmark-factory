"""Progressively replace frozen raw context targets with gold corrections."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import replace

from ebiblebench.models import Message, TrialSpec
from ebiblebench.sampling import stable_seed


def _load_context_bank(context):
    config = context.plan.data["context_bank"]
    root = context.plan.path.parent
    bank_path = (root / config["file"]).resolve()
    provenance_path = (root / config["provenance_file"]).resolve()
    rows = [
        json.loads(line)
        for line in bank_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    bank = {row["index"]: row for row in rows}
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(bank_path.read_bytes()).hexdigest()
    if digest != provenance["context_bank_sha256"]:
        raise ValueError("Frozen context bank does not match its recorded SHA-256")
    if set(bank) != set(context.approved_pool):
        raise ValueError("Frozen context bank and fixed approved pool differ")
    for index, row in bank.items():
        record = context.corpus.record(index)
        if row["source_text"] != record.source or row["gold_translation"] != record.target:
            raise ValueError(f"Frozen context row {index} does not match the corpus")
    return bank, digest, provenance


def _messages(source, examples, source_language, target_language):
    system = Message(
        "system",
        f"You are an expert translator. Translate the final source text from "
        f"{source_language} to {target_language}. Use the translation examples "
        "to learn vocabulary and style. Enclose only the final translation in "
        "<translation></translation> tags. Translate only one verse, use fewer "
        "than 100 words, do not repeat phrases, and provide no explanation.",
    )
    parts = ["Translation examples:"]
    for number, example in enumerate(examples, 1):
        parts.append(
            f"Example {number}:\nSource: {example.source}\nTranslation: {example.target}"
        )
    parts.append(f"Translate this final source text:\n{source}")
    return system, Message("user", "\n\n".join(parts))


def build_trials(context):
    plan = context.plan.data
    execution = plan["execution"]
    language = plan["languages"]
    bank, bank_sha256, provenance = _load_context_bank(context)
    counts = tuple(int(value) for value in plan["context_bank"]["corrected_counts"])
    example_count = int(plan["retrieval"]["examples"])
    if counts[0] != 0 or counts[-1] != example_count:
        raise ValueError("Correction doses must begin at zero and end at the example count")
    trials = []
    for unit in context.units:
        record = context.corpus.record(unit.target_index)
        retrieved = context.retrieve(
            unit, example_count, plan["retrieval"]["strategy"]
        )
        positions = list(range(len(retrieved)))
        random.Random(
            stable_seed(
                plan["sampling"]["seed"],
                unit.target_index,
                "correction-slot-order",
            )
        ).shuffle(positions)
        for corrected_count in counts:
            corrected_slots = set(positions[:corrected_count])
            examples = []
            for slot, example in enumerate(retrieved):
                row = bank[example.index]
                target = (
                    row["gold_translation"]
                    if slot in corrected_slots
                    else row["raw_translation"]
                )
                examples.append(replace(example, target=target))
            arm = f"corrected_{corrected_count:02d}"
            trials.append(
                TrialSpec(
                    trial_id=f"{arm}|{unit.unit_id}",
                    unit_id=unit.unit_id,
                    arm=arm,
                    model=str(execution["model"]),
                    messages=_messages(
                        record.source,
                        examples,
                        language["source"],
                        language["target"],
                    ),
                    source_text=record.source,
                    reference_text=record.target,
                    line_number=record.line_number,
                    temperature=float(execution.get("temperature", 0.0)),
                    max_tokens=int(execution.get("max_tokens", 500)),
                    metadata={
                        "target_index": unit.target_index,
                        "verse_reference": record.verse_reference,
                        "example_indices": [
                            example.index for example in retrieved
                        ],
                        "history_indices": [],
                        "retrieval_strategy": plan["retrieval"]["strategy"],
                        "corrected_example_count": corrected_count,
                        "raw_example_count": example_count - corrected_count,
                        "corrected_slots": sorted(corrected_slots),
                        "context_bank_sha256": bank_sha256,
                        "legacy_artifact_sha256": provenance[
                            "legacy_artifact_sha256"
                        ],
                    },
                )
            )
    return trials
