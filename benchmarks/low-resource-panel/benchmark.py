"""Multilingual, multimodel low-resource translation panel."""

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
    if counts != (0, 10):
        raise ValueError("The frozen low-resource screen compares only 0 and 10 examples")
    models = list(plan["models"])
    if len(models) != 3 or len({model["key"] for model in models}) != 3:
        raise ValueError("The frozen model panel must contain three unique model keys")

    maximum = int(plan["retrieval"]["max_examples"])
    retriever = BranchingBM25(
        context.corpus,
        coverage_weight=float(plan["retrieval"]["coverage_weight"]),
        max_restarts=int(plan["retrieval"]["max_restarts"]),
    )
    languages = _load_panel(context)
    execution = plan["execution"]
    trials = []

    for unit in context.units:
        templates = retriever.search_by_index(
            unit.target_index,
            maximum,
            allowed_indices=context.approved_pool,
        )
        if len(templates) != maximum:
            raise ValueError(
                f"Expected {maximum} examples for {unit.unit_id}; got {len(templates)}"
            )
        example_indices = [example.index for example in templates]
        prefix_hash = hashlib.sha256(
            json.dumps(example_indices, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        for language, corpus, target_sha256 in languages:
            code = str(language["code"])
            record = corpus.record(unit.target_index)
            unit_id = (
                f"verse-{unit.unit_number + 1:02d}-{code}-"
                f"line-{unit.target_index + 1:05d}"
            )
            localized_examples = [
                replace(
                    example,
                    target=corpus.target_lines[example.index].strip(),
                )
                for example in templates
            ]

            for model in models:
                for count in counts:
                    arm = f"{model['key']}_k{count:02d}"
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
                    trials.append(
                        TrialSpec(
                            trial_id=f"{arm}|{unit_id}",
                            unit_id=unit_id,
                            arm=arm,
                            model=str(model["id"]),
                            messages=messages,
                            source_text=record.source,
                            reference_text=record.target,
                            line_number=record.line_number,
                            temperature=float(execution.get("temperature", 0.0)),
                            max_tokens=int(execution.get("max_tokens", 256)),
                            metadata={
                                "target_index": unit.target_index,
                                "verse_reference": record.verse_reference,
                                "example_indices": example_indices[:count],
                                "history_indices": [],
                                "history_mode": "none",
                                "retrieval_strategy": "branching",
                                "retrieved_example_count": count,
                                "retrieval_prefix_sha256": prefix_hash,
                                "example_target_quality": "approved gold corpus reference",
                                "language_code": code,
                                "language_name": language["name"],
                                "language_family": language["family"],
                                "language_macroarea": language["macroarea"],
                                "target_script": language["script"],
                                "target_file": str(corpus.target_path),
                                "target_sha256": target_sha256,
                                "model_key": model["key"],
                                "model_label": model["label"],
                                "panel_resource_proxy": "absent from FLORES-200",
                            },
                        )
                    )
    return trials
