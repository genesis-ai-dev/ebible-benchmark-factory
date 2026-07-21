"""Fresh paired screen of Luna reasoning off versus low."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.models import TrialSpec
from ebiblebench.prompts import translation_messages
from ebiblebench.retrieval import BranchingBM25


MODEL_ID = "openai/gpt-5.6-luna"


def _load_checked(plan: dict, name: str):
    item = plan["frozen_inputs"][name]
    path = (Path(__file__).parent / item["file"]).resolve()
    if file_sha256(path) != item["sha256"]:
        raise ValueError(f"Frozen input changed: {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_trials(context):
    plan = context.plan.data
    execution = plan["execution"]
    if execution["model"] != MODEL_ID or execution.get("reasoning_effort") != "none":
        raise ValueError("Provider default must remain exact Luna with reasoning disabled")
    if execution.get("temperature") is not None:
        raise ValueError("Temperature must be omitted")
    _load_checked(plan, "selection_manifest")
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
            "prompt_bytes_identical_across_arms": True,
        }
        baseline = TrialSpec(
            trial_id=f"reasoning_none|{unit.unit_id}",
            unit_id=unit.unit_id,
            arm="reasoning_none",
            model=MODEL_ID,
            messages=messages,
            source_text=record.source,
            reference_text=record.target,
            line_number=record.line_number,
            temperature=None,
            max_tokens=int(execution["max_tokens"]),
            reasoning_effort="none",
            metadata={**common, "requested_reasoning_effort": "none"},
        )
        trials.extend(
            [
                baseline,
                replace(
                    baseline,
                    trial_id=f"reasoning_low|{unit.unit_id}",
                    arm="reasoning_low",
                    reasoning_effort="low",
                    metadata={**common, "requested_reasoning_effort": "low"},
                ),
            ]
        )
    if len(trials) != 30:
        raise ValueError(f"Expected thirty paired calls; got {len(trials)}")
    return trials
