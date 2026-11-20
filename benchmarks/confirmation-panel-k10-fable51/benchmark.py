"""Multi-model confirmation panel: 20 languages x 5 held-out verses at k=10."""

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
    assert source is not None and references is not None
    required = set(context.approved_pool) | {
        unit.target_index for unit in context.units
    }
    loaded = []
    for language in panel:
        target = Path(language["target_file"]).expanduser().resolve()
        corpus = CorpusPair.load(source, target, references)
        invalid = sorted(required.difference(corpus.valid_index_set))
        if invalid:
            raise ValueError(
                f"{language['code']} is missing frozen profile indices: {invalid[:5]}"
            )
        loaded.append((language, corpus, file_sha256(target)))
    return loaded


def build_trials(context):
    plan = context.plan.data
    execution = plan["execution"]
    temperature = execution.get("temperature")
    if temperature is None or float(temperature) != 0.0:
        raise ValueError("The confirmation panel runs every model at temperature 0")
    models = list(plan["models"])
    if len({model["key"] for model in models}) != len(models):
        raise ValueError("Model keys must be distinct")

    loaded = _load_panel(context)
    by_code = {str(language["code"]): (language, corpus, sha) for language, corpus, sha in loaded}
    if len(by_code) != 20 or len(context.units) != 100:
        raise ValueError("The panel requires 20 languages and 100 held-out sources")
    assignment_path = context.plan.resolve_path(str(plan["sampling"]["assignment_file"]))
    assignment = json.loads(assignment_path.read_text(encoding="utf-8"))
    per_language: dict[str, int] = {}
    for code in assignment.values():
        per_language[code] = per_language.get(code, 0) + 1
    if set(per_language) != set(by_code) or set(per_language.values()) != {5}:
        raise ValueError("Each language must own exactly five held-out sources")

    count = int(plan["retrieval"]["max_examples"])
    if count != 10:
        raise ValueError("The confirmation panel uses exactly 10 examples")
    retriever = BranchingBM25(
        context.corpus,
        coverage_weight=float(plan["retrieval"]["coverage_weight"]),
        max_restarts=int(plan["retrieval"]["max_restarts"]),
    )
    slots: dict[str, int] = {}
    trials = []
    for unit in context.units:
        code = assignment[str(unit.target_index)]
        language, corpus, target_sha256 = by_code[code]
        slots[code] = slots.get(code, 0) + 1
        templates = retriever.search_by_index(
            unit.target_index, count, allowed_indices=context.approved_pool
        )
        if len(templates) != count:
            raise ValueError(f"Expected {count} examples for {unit.unit_id}")
        example_indices = [example.index for example in templates]
        prefix_hash = hashlib.sha256(
            json.dumps(example_indices, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        record = corpus.record(unit.target_index)
        localized_examples = [
            replace(example, target=corpus.target_lines[example.index].strip())
            for example in templates
        ]
        max_tokens = int(
            execution["max_tokens"]
            if language["script"] == "Latin"
            else execution["non_latin_max_tokens"]
        )
        messages = translation_messages(
            corpus=corpus,
            target_index=unit.target_index,
            examples=localized_examples,
            source_language="English",
            target_language=f"{language['name']} (ISO {code}, {language['script']} script)",
        )
        unit_id = f"lang-{code}-verse-{slots[code]:02d}-line-{record.line_number:05d}-k10"
        for model in models:
            trials.append(
                TrialSpec(
                    trial_id=f"{model['key']}|{unit_id}",
                    unit_id=unit_id,
                    arm=str(model["key"]),
                    model=str(model["id"]),
                    messages=messages,
                    source_text=record.source,
                    reference_text=record.target,
                    line_number=record.line_number,
                    temperature=float(temperature),
                    max_tokens=max_tokens,
                    reasoning_effort=str(model["reasoning_effort"]),
                    metadata={
                        "target_index": unit.target_index,
                        "verse_reference": record.verse_reference,
                        "example_indices": example_indices,
                        "history_indices": [],
                        "history_mode": "none",
                        "retrieval_strategy": "branching",
                        "retrieved_example_count": count,
                        "retrieval_prefix_sha256": prefix_hash,
                        "example_target_quality": "approved gold corpus reference",
                        "verse_slot_within_language": slots[code],
                        "language_code": code,
                        "language_name": language["name"],
                        "language_family": language["family"],
                        "language_macroarea": language["macroarea"],
                        "target_script": language["script"],
                        "target_file": str(corpus.target_path),
                        "target_sha256": target_sha256,
                        "resource_tier": language["resource_tier"],
                        "model_key": model["key"],
                        "model_label": model["label"],
                        "model_reasoning_effort": model["reasoning_effort"],
                        "effective_max_tokens": max_tokens,
                    },
                )
            )

    expected = 100 * len(models)
    if len(trials) != expected:
        raise ValueError(f"Expected {expected} trials; built {len(trials)}")
    return trials
