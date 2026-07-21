"""Fresh confirmation of the outcome-discovered moderate-PEV gate."""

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
REFERENCE_HEADING = "Additional English meaning reference"


def _load_checked(plan: dict, name: str):
    item = plan["frozen_inputs"][name]
    path = (Path(__file__).parent / item["file"]).resolve()
    if file_sha256(path) != item["sha256"]:
        raise ValueError(f"Frozen input changed: {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_pev(plan: dict) -> list[str]:
    item = plan["english_alternate"]
    path = Path(item["file"]).expanduser().resolve()
    if file_sha256(path) != item["sha256"]:
        raise ValueError("Frozen PEV corpus changed")
    return path.read_text(encoding="utf-8").splitlines()


def _insert_reference(messages, reference_text: str):
    user = messages[1]
    if user.content.count(FINAL_SOURCE_MARKER) != 1:
        raise ValueError("Unexpected final-source prompt structure")
    before, final = user.content.split(FINAL_SOURCE_MARKER)
    section = (
        f"{REFERENCE_HEADING} (PEV corpus paraphrase):\n{reference_text}\n"
        "Use this independent English rendering only to clarify the meaning of "
        "the final source verse. The final source below is authoritative. Do not "
        "add explanatory information that is absent from it, and output only its "
        "natural Gata' translation."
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
    selection = _load_checked(plan, "selection_manifest")
    rows_by_index = {row["target_index"]: row for row in selection["rows"]}
    pev = _load_pev(plan)
    if len(pev) != context.corpus.line_count:
        raise ValueError("PEV line count changed")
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
        selected = rows_by_index[unit.target_index]
        ratio = float(selected["pev_expansion_ratio"])
        if not 2.0 <= ratio < 3.0:
            raise ValueError(f"Unit outside frozen expansion gate: {unit.unit_id}")
        examples = retriever.search_by_index(
            unit.target_index,
            int(retrieval["examples"]),
            allowed_indices=context.approved_pool,
        )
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
            "example_indices": [row.index for row in examples],
            "retrieved_example_count": 20,
            "fresh_outcome_blind_unit": True,
            "pev_reference_text": pev[unit.target_index].strip(),
            "pev_expansion_ratio": ratio,
            "gate_minimum_inclusive": 2.0,
            "gate_maximum_exclusive": 3.0,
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
            metadata={**common, "english_aid": "none"},
        )
        trials.extend(
            [
                baseline,
                replace(
                    baseline,
                    trial_id=f"pev_paraphrase|{unit.unit_id}",
                    arm="pev_paraphrase",
                    messages=_insert_reference(messages, common["pev_reference_text"]),
                    metadata={**common, "english_aid": "gated_pev_same_verse_paraphrase"},
                ),
            ]
        )
    if len(trials) != 48:
        raise ValueError(f"Expected forty-eight paired calls; got {len(trials)}")
    return trials
