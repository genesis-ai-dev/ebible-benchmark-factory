"""Luna capability profile across 20 written-resource-stratified languages."""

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
    if str(plan["execution"]["model"]) != "openai/gpt-5.6-luna":
        raise ValueError("The profile is frozen to exact GPT-5.6 Luna")
    if str(plan["execution"]["reasoning_effort"]) != "none":
        raise ValueError("Luna reasoning must remain disabled")
    if plan["execution"].get("temperature") is not None:
        raise ValueError("Temperature must be omitted for Luna")

    parent = plan["extension_parent"]
    parent_trials = context.plan.resolve_path(str(parent["trials_file"]))
    if file_sha256(parent_trials) != str(parent["trials_sha256"]):
        raise ValueError("Parent Luna cardinality evidence has changed")

    languages = _load_panel(context)
    if len(languages) != 20 or len(context.units) != 5:
        raise ValueError("The frozen profile requires 20 languages and 5 sources")
    tier_counts = {}
    for language, _, _ in languages:
        tier = str(language["resource_tier"])
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
    if tier_counts != {"sparse": 8, "moderate": 6, "broad": 6}:
        raise ValueError(f"Unexpected resource-tier allocation: {tier_counts}")

    maximum = int(plan["retrieval"]["max_examples"])
    if maximum != 20:
        raise ValueError("The capability profile uses exactly 20 examples")
    retriever = BranchingBM25(
        context.corpus,
        coverage_weight=float(plan["retrieval"]["coverage_weight"]),
        max_restarts=int(plan["retrieval"]["max_restarts"]),
    )
    execution = plan["execution"]
    templates_by_index = {}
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
        templates_by_index[unit.target_index] = templates

    trials = []
    for verse_slot, unit in enumerate(context.units, start=1):
        templates = templates_by_index[unit.target_index]
        example_indices = [example.index for example in templates]
        prefix_hash = hashlib.sha256(
            json.dumps(example_indices, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        for language_number, (language, corpus, target_sha256) in enumerate(
            languages, start=1
        ):
            code = str(language["code"])
            record = corpus.record(unit.target_index)
            localized_examples = [
                replace(
                    example,
                    target=corpus.target_lines[example.index].strip(),
                )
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
                target_language=(
                    f"{language['name']} (ISO {code}, {language['script']} script)"
                ),
            )
            source_block_id = f"shared-verse-{verse_slot:02d}-line-{record.line_number:05d}"
            condition_unit_id = (
                f"verse-{verse_slot:02d}-lang-{language_number:02d}-{code}-"
                f"line-{record.line_number:05d}-k20"
            )
            trials.append(
                TrialSpec(
                    trial_id=f"luna56|{condition_unit_id}",
                    unit_id=condition_unit_id,
                    arm="luna56",
                    model="openai/gpt-5.6-luna",
                    messages=messages,
                    source_text=record.source,
                    reference_text=record.target,
                    line_number=record.line_number,
                    temperature=None,
                    max_tokens=max_tokens,
                    reasoning_effort="none",
                    metadata={
                        "target_index": unit.target_index,
                        "verse_reference": record.verse_reference,
                        "example_indices": example_indices,
                        "history_indices": [],
                        "history_mode": "none",
                        "retrieval_strategy": "branching",
                        "retrieved_example_count": 20,
                        "retrieval_prefix_sha256": prefix_hash,
                        "example_target_quality": "approved gold corpus reference",
                        "source_block_id": source_block_id,
                        "shared_verse_slot": verse_slot,
                        "language_panel_index": language_number,
                        "language_code": code,
                        "language_name": language["name"],
                        "language_family": language["family"],
                        "language_macroarea": language["macroarea"],
                        "target_script": language["script"],
                        "target_file": str(corpus.target_path),
                        "target_sha256": target_sha256,
                        "resource_tier": language["resource_tier"],
                        "wikipedia_project": language.get("wikipedia_project"),
                        "wikipedia_articles": language["wikipedia_articles"],
                        "flores200_code": language.get("flores200_code"),
                        "resource_proxy": "frozen Wikipedia/FLORES written-resource tier",
                        "model_key": "luna56",
                        "model_label": "GPT-5.6 Luna",
                        "model_reasoning_effort": "none",
                        "effective_max_tokens": max_tokens,
                        "parent_run_id": parent["run_id"],
                        "parent_trials_sha256": parent["trials_sha256"],
                    },
                )
            )

    if len(trials) != int(plan["cost_control"]["planned_api_calls"]):
        raise ValueError(f"Expected 100 trials; built {len(trials)}")
    return trials
