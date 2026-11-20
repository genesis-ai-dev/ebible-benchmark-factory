#!/usr/bin/env python3
"""Offline audit for the frozen budgeted multilingual design."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from ebiblebench.corpus import file_sha256, normalize_text
from ebiblebench.experiment import load_experiment, validate_trials


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "benchmark",
        nargs="?",
        type=Path,
        default=Path(__file__).parent,
    )
    args = parser.parse_args()
    benchmark = args.benchmark.expanduser().resolve()
    _, context, trials = load_experiment(benchmark)
    report = validate_trials(context, trials)
    if report["errors"]:
        raise ValueError(report["errors"])

    plan = context.plan.data
    provenance = json.loads(
        (benchmark / "data" / "provenance.json").read_text(encoding="utf-8")
    )
    approved_path = benchmark / "data" / "approved_indices.json"
    evaluation_path = benchmark / "data" / "evaluation_indices.json"
    if file_sha256(approved_path) != provenance["approved_sha256"]:
        raise ValueError("Approved-pool file differs from frozen provenance")
    if file_sha256(evaluation_path) != provenance["evaluation_sha256"]:
        raise ValueError("Evaluation file differs from frozen provenance")

    approved_sources = {
        normalize_text(context.corpus.source_lines[index])
        for index in context.approved_pool
    }
    evaluation_sources = {
        normalize_text(context.corpus.source_lines[unit.target_index])
        for unit in context.units
    }
    if approved_sources.intersection(evaluation_sources):
        raise ValueError("Normalized source duplicates cross the pool/evaluation split")

    panel = list(plan["language_panel"])
    models = list(plan["models"])
    expected_languages = {row["code"] for row in panel}
    expected_models = {row["key"] for row in models}
    expected_reasoning = {
        row["key"]: row["reasoning_effort"] for row in models
    }
    evaluation_indices = {unit.target_index for unit in context.units}
    conditions_by_language: dict[str, Counter] = defaultdict(Counter)
    source_blocks_by_language: dict[str, set[str]] = defaultdict(set)
    counts_by_source: dict[str, set[int]] = defaultdict(set)
    anchor_by_source: dict[str, bool] = {}
    arms_by_unit: dict[str, set[str]] = defaultdict(set)
    prompt_hashes: dict[tuple[str, int, int], set[str]] = defaultdict(set)
    examples_by_cell: dict[tuple[str, int, int], tuple[int, ...]] = {}
    unit_metadata: dict[str, tuple[str, int]] = {}

    for trial in trials:
        metadata = trial.metadata
        language = str(metadata["language_code"])
        model = str(metadata["model_key"])
        count = int(metadata["retrieved_example_count"])
        target_index = int(metadata["target_index"])
        source_block = str(metadata["source_block_id"])
        if language not in expected_languages or model not in expected_models:
            raise ValueError(f"Unexpected panel identity in {trial.trial_id}")
        if count not in {0, 3, 10}:
            raise ValueError(f"Unexpected retrieval count in {trial.trial_id}")
        if trial.arm != model:
            raise ValueError(f"Model arm mismatch in {trial.trial_id}")
        if trial.reasoning_effort != expected_reasoning[model]:
            raise ValueError(f"Reasoning-effort mismatch in {trial.trial_id}")
        if trial.temperature != plan["execution"]["temperature"]:
            raise ValueError(f"Temperature differs from the plan in {trial.trial_id}")
        if metadata.get("extension_parent_prompt_hash") != trial.prompt_hash:
            raise ValueError(f"Parent prompt hash mismatch in {trial.trial_id}")
        expected_max_tokens = (
            int(plan["execution"]["non_latin_max_tokens"])
            if metadata["target_script"] != "Latin"
            else int(plan["execution"]["max_tokens"])
        )
        if trial.max_tokens != expected_max_tokens:
            raise ValueError(f"Completion-cap mismatch in {trial.trial_id}")
        examples = tuple(int(index) for index in metadata["example_indices"])
        if len(examples) != count:
            raise ValueError(f"Example-count mismatch in {trial.trial_id}")
        if set(examples).intersection(evaluation_indices):
            raise ValueError(f"Evaluation leakage in {trial.trial_id}")

        conditions_by_language[language][count] += 1
        source_blocks_by_language[language].add(source_block)
        counts_by_source[source_block].add(count)
        is_anchor = bool(metadata["anchor_for_context_curve"])
        if source_block in anchor_by_source and anchor_by_source[source_block] != is_anchor:
            raise ValueError(f"Anchor status changes within {source_block}")
        anchor_by_source[source_block] = is_anchor
        arms_by_unit[trial.unit_id].add(trial.arm)
        prompt_hashes[(language, count, target_index)].add(trial.prompt_hash)
        unit_metadata[trial.unit_id] = (language, count)
        cell = (language, count, target_index)
        previous = examples_by_cell.setdefault(cell, examples)
        if previous != examples:
            raise ValueError(f"Retrieved examples differ across models in {cell}")

    if any(arms != expected_models for arms in arms_by_unit.values()):
        raise ValueError("At least one condition unit is missing a model arm")
    if any(len(hashes) != 1 for hashes in prompt_hashes.values()):
        raise ValueError("Prompts differ between models for the same condition")
    for source_block, counts in counts_by_source.items():
        expected = {0, 3, 10} if anchor_by_source[source_block] else {10}
        if counts != expected:
            raise ValueError(f"Wrong context counts for {source_block}: {counts}")

    for language in expected_languages:
        if len(source_blocks_by_language[language]) != 3:
            raise ValueError(f"{language} does not have three independent verses")
        # Counter includes one entry per model.
        if conditions_by_language[language] != Counter(
            {10: 3 * len(expected_models), 0: len(expected_models), 3: len(expected_models)}
        ):
            raise ValueError(
                f"{language} has the wrong model/count allocation: "
                f"{conditions_by_language[language]}"
            )

    for language in expected_languages:
        anchors = [
            source
            for source in source_blocks_by_language[language]
            if anchor_by_source[source]
        ]
        if len(anchors) != 1:
            raise ValueError(f"{language} must have exactly one context anchor")
        anchor = anchors[0]
        three = examples_by_cell[
            (
                language,
                3,
                next(
                    int(trial.metadata["target_index"])
                    for trial in trials
                    if trial.metadata["source_block_id"] == anchor
                ),
            )
        ]
        ten = examples_by_cell[
            (
                language,
                10,
                next(
                    int(trial.metadata["target_index"])
                    for trial in trials
                    if trial.metadata["source_block_id"] == anchor
                ),
            )
        ]
        if three != ten[:3]:
            raise ValueError(f"Three-shot retrieval is not nested for {language}")

    smoke_units = sorted(arms_by_unit)[:3]
    smoke_cells = {unit_metadata[unit] for unit in smoke_units}
    if smoke_cells != {(panel[0]["code"], count) for count in (0, 3, 10)}:
        raise ValueError("--smoke 3 is not the intended first-language anchor")

    payload = {
        "status": "passed",
        "languages": len(expected_languages),
        "language_families": len({row["family"] for row in panel}),
        "macroareas": sorted({row["macroarea"] for row in panel}),
        "scripts": sorted({row["script"] for row in panel}),
        "models": len(expected_models),
        "example_counts": [0, 3, 10],
        "independent_verses_per_language": 3,
        "context_anchors_per_language": 1,
        "multilingual_source_units": len(counts_by_source),
        "paired_condition_units": len(arms_by_unit),
        "trials": len(trials),
        "smoke_calls": len(smoke_units) * len(expected_models),
        "approved_examples_checked": sum(
            len(trial.metadata["example_indices"]) for trial in trials
        ),
        "model_invariant_prompt_groups": len(prompt_hashes),
        "validation_warnings": report["warnings"],
    }
    if payload["trials"] != int(plan["cost_control"]["planned_api_calls"]):
        raise ValueError("Generated call count differs from the frozen cost plan")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
