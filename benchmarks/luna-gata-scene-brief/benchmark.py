"""Paired Gata' screen of scene-brief span drafting versus span few-shot."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.models import TrialSpec
from ebiblebench.retrieval import BranchingBM25

import sys

sys.path.insert(0, str(Path(__file__).parent))
from scene import (
    MODEL_ID,
    PROMPT_VERSION,
    cell_messages,
    scene_draft_messages,
    span_messages,
)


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
        raise ValueError("Screen requires exact Luna with reasoning disabled")
    if execution.get("temperature") is not None:
        raise ValueError("Temperature must be omitted")
    selection = _load_checked(plan, "selection_manifest")
    spans = selection["spans"]
    if len(spans) != 8:
        raise ValueError("Screen requires eight frozen spans")
    by_index = {}
    for span in spans:
        if len(span["indices"]) != 3:
            raise ValueError(f"Span {span['span_id']} is not three verses")
        for slot, index in enumerate(span["indices"]):
            by_index[index] = (span, slot)
    if set(by_index) != {unit.target_index for unit in context.units}:
        raise ValueError("Evaluation units do not match frozen spans")

    retrieval = plan["retrieval"]
    retriever = BranchingBM25(
        context.corpus,
        coverage_weight=float(retrieval["coverage_weight"]),
        max_restarts=int(retrieval["max_restarts"]),
    )
    examples_by_span = {}
    for span in spans:
        query = " ".join(
            context.corpus.source_lines[index].strip() for index in span["indices"]
        )
        examples = retriever.search(
            query,
            int(retrieval["examples"]),
            allowed_indices=context.approved_pool,
            exclude_indices=span["indices"],
        )
        if len(examples) != 10:
            raise ValueError(f"Expected 10 examples for {span['span_id']}")
        examples_by_span[span["span_id"]] = examples

    pool_hash = hashlib.sha256(
        json.dumps(sorted(context.approved_pool), separators=(",", ":")).encode()
    ).hexdigest()
    trials = []
    for unit in context.units:
        record = context.corpus.record(unit.target_index)
        span, slot = by_index[unit.target_index]
        examples = examples_by_span[span["span_id"]]
        items = [
            (
                context.corpus.verse_references[index],
                context.corpus.source_lines[index].strip(),
            )
            for index in span["indices"]
        ]
        common = {
            "target_index": unit.target_index,
            "verse_slot": slot,
            "span_id": span["span_id"],
            "span_indices": span["indices"],
            "span_references": span["references"],
            "genre": span["genre"],
            "verse_reference": record.verse_reference,
            "language_code": "gaq",
            "language_name": "Gata'",
            "language_family": "Austroasiatic",
            "target_script": "Odia",
            "resource_tier": "sparse",
            "retrieval_strategy": "branching",
            "retrieval_query": "concatenated_span_source",
            "approved_pool_sha256": pool_hash,
            "example_indices": [row.index for row in examples],
            "retrieved_example_count": 10,
            "fresh_outcome_blind_unit": True,
            "prompt_version": PROMPT_VERSION,
        }
        trials.extend(
            [
                TrialSpec(
                    trial_id=f"cell_fewshot|{unit.unit_id}",
                    unit_id=unit.unit_id,
                    arm="cell_fewshot",
                    model=MODEL_ID,
                    messages=cell_messages(source=record.source, examples=examples),
                    source_text=record.source,
                    reference_text=record.target,
                    line_number=record.line_number,
                    temperature=None,
                    max_tokens=int(execution["max_tokens"]),
                    reasoning_effort="none",
                    metadata={**common, "call_kind": "cell"},
                ),
                TrialSpec(
                    trial_id=f"span_fewshot|{unit.unit_id}",
                    unit_id=unit.unit_id,
                    arm="span_fewshot",
                    model=MODEL_ID,
                    messages=span_messages(items=items, examples=examples),
                    source_text=record.source,
                    reference_text=record.target,
                    line_number=record.line_number,
                    output_tag=None,
                    require_output_tag=False,
                    temperature=None,
                    max_tokens=int(execution["span_max_tokens"]),
                    reasoning_effort="none",
                    metadata={**common, "call_kind": "span_shared"},
                ),
                TrialSpec(
                    trial_id=f"scene_brief|{unit.unit_id}",
                    unit_id=unit.unit_id,
                    arm="scene_brief",
                    model=MODEL_ID,
                    messages=scene_draft_messages(items=items, examples=examples),
                    source_text=record.source,
                    reference_text=record.target,
                    line_number=record.line_number,
                    output_tag=None,
                    require_output_tag=False,
                    temperature=None,
                    max_tokens=int(execution["span_max_tokens"]),
                    reasoning_effort="none",
                    metadata={**common, "call_kind": "scene_draft_template"},
                ),
            ]
        )
    if len(trials) != 72:
        raise ValueError(f"Expected 72 paired verse trials; got {len(trials)}")
    return trials
