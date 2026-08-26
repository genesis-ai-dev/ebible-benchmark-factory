"""Sparse-panel confirmation of scene-brief span drafting."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from ebiblebench.corpus import CorpusPair, file_sha256
from ebiblebench.models import TrialSpec
from ebiblebench.retrieval import BranchingBM25

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "luna-gata-scene-brief"))
from scene import MODEL_ID, PROMPT_VERSION, scene_draft_messages, span_messages


def _load_checked(plan: dict, name: str):
    item = plan["frozen_inputs"][name]
    path = (Path(__file__).parent / item["file"]).resolve()
    if file_sha256(path) != item["sha256"]:
        raise ValueError(f"Frozen input changed: {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_panel(context):
    plan = context.plan.data
    panel = list(plan["language_panel"])
    configured = {
        str(Path(path).expanduser().resolve())
        for path in plan["corpus"]["target_files"]
    }
    panel_targets = {
        str(Path(language["target_file"]).expanduser().resolve())
        for language in panel
    }
    if configured != panel_targets:
        raise ValueError("corpus.target_files and language_panel targets must match")
    source = context.plan.corpus_path("source_file")
    references = context.plan.corpus_path("verse_reference_file")
    assert source is not None and references is not None
    required = set(context.approved_pool) | {unit.target_index for unit in context.units}
    loaded = []
    for language in panel:
        target = Path(language["target_file"]).expanduser().resolve()
        corpus = CorpusPair.load(source, target, references)
        missing = sorted(required.difference(corpus.valid_index_set))
        if missing:
            raise ValueError(f"{language['code']} is missing frozen indices: {missing[:5]}")
        loaded.append((language, corpus, file_sha256(target)))
    return loaded


def build_trials(context):
    plan = context.plan.data
    execution = plan["execution"]
    if execution["model"] != MODEL_ID or execution.get("reasoning_effort") != "none":
        raise ValueError("Confirmation requires exact Luna with reasoning disabled")
    if execution.get("temperature") is not None:
        raise ValueError("Temperature must be omitted")
    selection = _load_checked(plan, "selection_manifest")
    spans = selection["spans"]
    if len(spans) != 5:
        raise ValueError("Confirmation requires five frozen spans")
    by_index = {}
    for span in spans:
        if len(span["indices"]) != 3:
            raise ValueError(f"Span {span['span_id']} is not three verses")
        for slot, index in enumerate(span["indices"]):
            by_index[index] = (span, slot)
    if set(by_index) != {unit.target_index for unit in context.units}:
        raise ValueError("Evaluation units do not match frozen spans")

    languages = _load_panel(context)
    if len(languages) != 8:
        raise ValueError("Confirmation requires the frozen eight-language panel")
    retrieval = plan["retrieval"]
    pool_hash = hashlib.sha256(
        json.dumps(sorted(context.approved_pool), separators=(",", ":")).encode()
    ).hexdigest()
    trials = []
    for language, corpus, target_sha256 in languages:
        retriever = BranchingBM25(
            corpus,
            coverage_weight=float(retrieval["coverage_weight"]),
            max_restarts=int(retrieval["max_restarts"]),
        )
        examples_by_span = {}
        for span in spans:
            query = " ".join(corpus.source_lines[index].strip() for index in span["indices"])
            examples = retriever.search(
                query,
                int(retrieval["examples"]),
                allowed_indices=context.approved_pool,
                exclude_indices=span["indices"],
            )
            if len(examples) != 10:
                raise ValueError(f"Expected 10 examples for {language['code']} {span['span_id']}")
            examples_by_span[span["span_id"]] = examples
        code = language["code"]
        target_language = f"{language['name']} (ISO {code}, {language['script']} script)"
        for unit in context.units:
            record = corpus.record(unit.target_index)
            span, slot = by_index[unit.target_index]
            examples = examples_by_span[span["span_id"]]
            items = [
                (corpus.verse_references[index], corpus.source_lines[index].strip())
                for index in span["indices"]
            ]
            unit_id = f"{code}|{span['span_id']}|line-{record.line_number:05d}"
            common = {
                "target_index": unit.target_index,
                "verse_slot": slot,
                "span_id": span["span_id"],
                "span_indices": span["indices"],
                "span_references": span["references"],
                "genre": span["genre"],
                "verse_reference": record.verse_reference,
                "language_code": code,
                "language_name": language["name"],
                "language_family": language["family"],
                "language_macroarea": language["macroarea"],
                "target_script": language["script"],
                "target_file": str(corpus.target_path),
                "target_sha256": target_sha256,
                "resource_tier": "sparse",
                "target_language_label": target_language,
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
                        trial_id=f"span_fewshot|{unit_id}",
                        unit_id=unit_id,
                        arm="span_fewshot",
                        model=MODEL_ID,
                        messages=span_messages(
                            items=items,
                            examples=examples,
                            target_language=target_language,
                        ),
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
                        trial_id=f"scene_brief|{unit_id}",
                        unit_id=unit_id,
                        arm="scene_brief",
                        model=MODEL_ID,
                        messages=scene_draft_messages(
                            items=items,
                            examples=examples,
                            target_language=target_language,
                        ),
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
    if len(trials) != 240:
        raise ValueError(f"Expected 240 paired trials; got {len(trials)}")
    return trials
