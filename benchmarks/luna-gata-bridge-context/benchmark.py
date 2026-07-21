"""Fresh paired test of same-verse Odia and Hindi bridge context."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.models import Message, TrialSpec
from ebiblebench.prompts import translation_messages
from ebiblebench.retrieval import BranchingBM25


MODEL_ID = "openai/gpt-5.6-luna"
FINAL_SOURCE_MARKER = "Translate this next source verse:\n"
BRIDGE_HEADING = "Additional same-verse meaning reference"


def _load_checked(plan: dict, name: str):
    item = plan["frozen_inputs"][name]
    path = (Path(__file__).parent / item["file"]).resolve()
    if file_sha256(path) != item["sha256"]:
        raise ValueError(f"Frozen input changed: {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_bridge(plan: dict, name: str) -> list[str]:
    item = plan["bridges"][name]
    path = Path(item["file"]).expanduser().resolve()
    if file_sha256(path) != item["sha256"]:
        raise ValueError(f"Frozen bridge corpus changed: {name}")
    return path.read_text(encoding="utf-8").splitlines()


def _insert_bridge(messages, *, language: str, bridge_text: str):
    user = messages[1]
    if user.content.count(FINAL_SOURCE_MARKER) != 1:
        raise ValueError("Unexpected final-source prompt structure")
    before, final = user.content.split(FINAL_SOURCE_MARKER)
    section = (
        f"{BRIDGE_HEADING} ({language}; this is not Gata'):\n"
        f"{bridge_text}\n"
        "Use this independent translation only to clarify the meaning and "
        "structure of the final English source. The English source is "
        "authoritative. Do not copy bridge-language wording; produce natural Gata'."
    )
    return messages[0], Message(
        "user", f"{before}{section}\n\n{FINAL_SOURCE_MARKER}{final}"
    )


def build_trials(context):
    plan = context.plan.data
    execution = plan["execution"]
    if execution["model"] != MODEL_ID or execution.get("reasoning_effort") != "none":
        raise ValueError("Screen requires exact Luna with reasoning disabled")
    if execution.get("temperature") is not None:
        raise ValueError("Temperature must be omitted")
    _load_checked(plan, "selection_manifest")
    bridges = {
        name: _load_bridge(plan, name) for name in ("odia", "hindi")
    }
    if any(len(lines) != context.corpus.line_count for lines in bridges.values()):
        raise ValueError("Bridge line count changed")
    retrieval = plan["retrieval"]
    retriever = BranchingBM25(
        context.corpus,
        coverage_weight=float(retrieval["coverage_weight"]),
        max_restarts=int(retrieval["max_restarts"]),
    )
    pool_hash = hashlib.sha256(
        json.dumps(sorted(context.approved_pool), separators=(",", ":")).encode()
    ).hexdigest()
    trials = []
    for unit in context.units:
        record = context.corpus.record(unit.target_index)
        examples = retriever.search_by_index(
            unit.target_index,
            int(retrieval["examples"]),
            allowed_indices=context.approved_pool,
        )
        example_indices = [row.index for row in examples]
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
            "language_code": "gaq",
            "language_name": "Gata'",
            "language_family": "Austroasiatic",
            "target_script": "Odia",
            "resource_tier": "sparse",
            "retrieval_strategy": "branching",
            "approved_pool_sha256": pool_hash,
            "example_indices": example_indices,
            "retrieved_example_count": 20,
            "fresh_outcome_blind_unit": True,
            "odia_bridge_text": bridges["odia"][unit.target_index].strip(),
            "hindi_bridge_text": bridges["hindi"][unit.target_index].strip(),
        }
        baseline = TrialSpec(
            trial_id=f"gold_20|{unit.unit_id}",
            unit_id=unit.unit_id,
            arm="gold_20",
            model=MODEL_ID,
            messages=messages,
            source_text=record.source,
            reference_text=record.target,
            line_number=record.line_number,
            temperature=None,
            max_tokens=int(execution["max_tokens"]),
            reasoning_effort="none",
            metadata={**common, "bridge_language": None, "aid": "none"},
        )
        trials.extend(
            [
                baseline,
                replace(
                    baseline,
                    trial_id=f"odia_bridge|{unit.unit_id}",
                    arm="odia_bridge",
                    messages=_insert_bridge(
                        messages,
                        language="Odia",
                        bridge_text=common["odia_bridge_text"],
                    ),
                    metadata={
                        **common,
                        "bridge_language": "Odia",
                        "bridge_same_script_as_target": True,
                        "aid": "same_verse_high_resource_bridge",
                    },
                ),
                replace(
                    baseline,
                    trial_id=f"hindi_bridge|{unit.unit_id}",
                    arm="hindi_bridge",
                    messages=_insert_bridge(
                        messages,
                        language="Hindi",
                        bridge_text=common["hindi_bridge_text"],
                    ),
                    metadata={
                        **common,
                        "bridge_language": "Hindi",
                        "bridge_same_script_as_target": False,
                        "aid": "same_verse_high_resource_bridge",
                    },
                ),
            ]
        )
    if len(trials) != 30:
        raise ValueError(f"Expected thirty paired calls; got {len(trials)}")
    return trials
