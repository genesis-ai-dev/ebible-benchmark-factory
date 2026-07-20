#!/usr/bin/env python3
"""Offline audit for the frozen multilingual factorial design."""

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
        (benchmark / "data" / "provenance.json").read_text(
            encoding="utf-8"
        )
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
    expected_languages = {row["code"] for row in plan["language_panel"]}
    expected_models = {row["key"] for row in plan["models"]}
    evaluation_indices = {unit.target_index for unit in context.units}
    unit_counts = Counter()
    arms_by_unit: dict[str, set[str]] = defaultdict(set)
    prompt_hashes: dict[tuple[str, int, int], set[str]] = defaultdict(set)

    for trial in trials:
        metadata = trial.metadata
        language = str(metadata["language_code"])
        model = str(metadata["model_key"])
        count = int(metadata["retrieved_example_count"])
        target_index = int(metadata["target_index"])
        if language not in expected_languages or model not in expected_models:
            raise ValueError(f"Unexpected panel identity in {trial.trial_id}")
        if count not in {0, 10}:
            raise ValueError(f"Unexpected retrieval count in {trial.trial_id}")
        examples = list(metadata["example_indices"])
        if len(examples) != count:
            raise ValueError(f"Example-count mismatch in {trial.trial_id}")
        if set(examples).intersection(evaluation_indices):
            raise ValueError(f"Evaluation leakage in {trial.trial_id}")
        unit_counts[language] += 1
        arms_by_unit[trial.unit_id].add(trial.arm)
        prompt_hashes[(language, count, target_index)].add(trial.prompt_hash)

    expected_arms = {
        f"{model}_k{count:02d}"
        for model in expected_models
        for count in (0, 10)
    }
    if any(arms != expected_arms for arms in arms_by_unit.values()):
        raise ValueError("At least one multilingual unit is missing a factorial arm")
    if any(len(hashes) != 1 for hashes in prompt_hashes.values()):
        raise ValueError("Prompts differ between models for the same language/count/unit")

    units_per_language = int(plan["sampling"]["sample_size"])
    expected_trials_per_language = units_per_language * len(expected_arms)
    if any(
        unit_counts[language] != expected_trials_per_language
        for language in expected_languages
    ):
        raise ValueError("A language has the wrong number of trials")

    payload = {
        "status": "passed",
        "languages": len(expected_languages),
        "language_families": len(
            {row["family"] for row in plan["language_panel"]}
        ),
        "scripts": sorted({row["script"] for row in plan["language_panel"]}),
        "models": len(expected_models),
        "example_counts": [0, 10],
        "verses_per_language": units_per_language,
        "multilingual_units": len(arms_by_unit),
        "trials": len(trials),
        "approved_examples_checked": sum(
            len(trial.metadata["example_indices"]) for trial in trials
        ),
        "model_invariant_prompt_groups": len(prompt_hashes),
        "validation_warnings": report["warnings"],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
