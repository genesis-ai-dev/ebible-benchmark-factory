"""Budgeted multilingual, multimodel low-resource translation screen."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from ebiblebench.corpus import CorpusPair, file_sha256
from ebiblebench.models import TrialSpec
from ebiblebench.prompts import translation_messages
from ebiblebench.retrieval import BranchingBM25


def _load_panel(context):
    plan = context.plan.data
    panel = list(plan["language_panel"])
    configured_targets = {
        str(Path(path).expanduser().resolve())
        for path in plan["corpus"]["target_files"]
    }
    panel_targets = {
        str(Path(language["target_file"]).expanduser().resolve())
        for language in panel
    }
    if configured_targets != panel_targets:
        raise ValueError("corpus.target_files and language_panel targets must match")

    source = context.plan.corpus_path("source_file")
    references = context.plan.corpus_path("verse_reference_file")
    assert source is not None
    loaded = []
    for language in panel:
        target = Path(language["target_file"]).expanduser().resolve()
        corpus = CorpusPair.load(source, target, references)
        required = set(context.approved_pool) | {
            unit.target_index for unit in context.units
        }
        invalid = sorted(required.difference(corpus.valid_index_set))
        if invalid:
            raise ValueError(
                f"{language['code']} is missing frozen panel indices: {invalid[:5]}"
            )
        loaded.append((language, corpus, file_sha256(target)))
    return loaded


def build_trials(context):
    plan = context.plan.data
    counts = tuple(int(count) for count in plan["retrieval"]["counts"])
    if counts != (0, 3, 10):
        raise ValueError("The frozen screen compares exactly 0, 3, and 10 examples")
    models = list(plan["models"])
    if {model["key"] for model in models} != {"fable", "sonnet", "qwen"}:
        raise ValueError("The frozen model panel must be Fable, Sonnet, and Qwen")

    languages = _load_panel(context)
    verses_per_language = int(plan["sampling"]["verses_per_language"])
    expected_units = len(languages) * verses_per_language
    if len(context.units) != expected_units:
        raise ValueError(
            f"Expected {expected_units} frozen source units; got {len(context.units)}"
        )

    maximum = int(plan["retrieval"]["max_examples"])
    retriever = BranchingBM25(
        context.corpus,
        coverage_weight=float(plan["retrieval"]["coverage_weight"]),
        max_restarts=int(plan["retrieval"]["max_restarts"]),
    )
    execution = plan["execution"]
    trials = []

    for language_number, (language, corpus, target_sha256) in enumerate(
        languages, start=1
    ):
        start = (language_number - 1) * verses_per_language
        assigned_units = context.units[start : start + verses_per_language]
        code = str(language["code"])

        for verse_slot, unit in enumerate(assigned_units, start=1):
            templates = retriever.search_by_index(
                unit.target_index,
                maximum,
                allowed_indices=context.approved_pool,
            )
            if len(templates) != maximum:
                raise ValueError(
                    f"Expected {maximum} examples for {unit.unit_id}; "
                    f"got {len(templates)}"
                )
            example_indices = [example.index for example in templates]
            prefix_hash = hashlib.sha256(
                json.dumps(example_indices, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            record = corpus.record(unit.target_index)
            localized_examples = [
                replace(
                    example,
                    target=corpus.target_lines[example.index].strip(),
                )
                for example in templates
            ]
            source_block_id = (
                f"lang-{language_number:02d}-{code}-verse-{verse_slot:02d}-"
                f"line-{unit.target_index + 1:05d}"
            )
            is_anchor = verse_slot == 1
            unit_counts = counts if is_anchor else (10,)

            for count in unit_counts:
                role = "anchor" if is_anchor else "supplement"
                condition_unit_id = f"{source_block_id}-{role}-k{count:02d}"
                max_tokens = int(
                    execution.get("non_latin_max_tokens", 768)
                    if language["script"] != "Latin"
                    else execution.get("max_tokens", 256)
                )
                messages = translation_messages(
                    corpus=corpus,
                    target_index=unit.target_index,
                    examples=localized_examples[:count],
                    source_language="English",
                    target_language=(
                        f"{language['name']} (ISO {code}, "
                        f"{language['script']} script)"
                    ),
                )
                for model in models:
                    trials.append(
                        TrialSpec(
                            trial_id=f"{model['key']}|{condition_unit_id}",
                            unit_id=condition_unit_id,
                            arm=str(model["key"]),
                            model=str(model["id"]),
                            messages=messages,
                            source_text=record.source,
                            reference_text=record.target,
                            line_number=record.line_number,
                            temperature=float(execution.get("temperature", 0.0)),
                            max_tokens=int(model.get("max_tokens", max_tokens)),
                            reasoning_effort=str(model["reasoning_effort"]),
                            metadata={
                                "target_index": unit.target_index,
                                "verse_reference": record.verse_reference,
                                "example_indices": example_indices[:count],
                                "history_indices": [],
                                "history_mode": "none",
                                "retrieval_strategy": "branching",
                                "retrieved_example_count": count,
                                "retrieval_prefix_sha256": prefix_hash,
                                "example_target_quality": (
                                    "approved gold corpus reference"
                                ),
                                "source_block_id": source_block_id,
                                "anchor_for_context_curve": is_anchor,
                                "verse_slot_within_language": verse_slot,
                                "language_code": code,
                                "language_name": language["name"],
                                "language_family": language["family"],
                                "language_macroarea": language["macroarea"],
                                "target_script": language["script"],
                                "target_file": str(corpus.target_path),
                                "target_sha256": target_sha256,
                                "model_key": model["key"],
                                "model_label": model["label"],
                                "model_reasoning_effort": model["reasoning_effort"],
                                "effective_max_tokens": max_tokens,
                                "panel_resource_proxy": "absent from FLORES-200",
                            },
                        )
                    )
    return trials
