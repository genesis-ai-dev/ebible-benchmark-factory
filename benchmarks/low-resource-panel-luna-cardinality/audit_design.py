#!/usr/bin/env python3
"""Offline audit for the frozen Luna 10/15/20 cardinality design."""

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
        "benchmark", nargs="?", type=Path, default=Path(__file__).parent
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
        raise ValueError("Normalized source duplicates cross pool/evaluation split")

    expected_arms = {"k10", "k15", "k20"}
    expected_counts = {"k10": 10, "k15": 15, "k20": 20}
    evaluation_indices = {unit.target_index for unit in context.units}
    rows_by_unit: dict[str, dict[str, object]] = defaultdict(dict)
    units_by_language: Counter[str] = Counter()
    seen_unit_languages: dict[str, str] = {}

    for trial in trials:
        metadata = trial.metadata
        if trial.arm not in expected_arms:
            raise ValueError(f"Unexpected arm in {trial.trial_id}")
        if trial.model != "openai/gpt-5.6-luna":
            raise ValueError(f"Wrong exact model in {trial.trial_id}")
        if trial.reasoning_effort != "none" or trial.temperature is not None:
            raise ValueError(f"Wrong reasoning/temperature in {trial.trial_id}")
        count = int(metadata["retrieved_example_count"])
        if count != expected_counts[trial.arm]:
            raise ValueError(f"Arm/count mismatch in {trial.trial_id}")
        examples = tuple(int(index) for index in metadata["example_indices"])
        if len(examples) != count:
            raise ValueError(f"Example-count mismatch in {trial.trial_id}")
        if not set(examples).issubset(context.approved_pool):
            raise ValueError(f"Example outside approved pool in {trial.trial_id}")
        if set(examples).intersection(evaluation_indices):
            raise ValueError(f"Evaluation leakage in {trial.trial_id}")
        expected_max = (
            int(plan["execution"]["non_latin_max_tokens"])
            if metadata["target_script"] != "Latin"
            else int(plan["execution"]["max_tokens"])
        )
        if trial.max_tokens != expected_max:
            raise ValueError(f"Completion cap changed in {trial.trial_id}")
        rows_by_unit[trial.unit_id][trial.arm] = trial
        seen_unit_languages.setdefault(
            trial.unit_id, str(metadata["language_code"])
        )

    if len(rows_by_unit) != 24:
        raise ValueError(f"Expected 24 paired units; got {len(rows_by_unit)}")
    for unit_id, rows in rows_by_unit.items():
        if set(rows) != expected_arms:
            raise ValueError(f"{unit_id} is missing a cardinality arm")
        ten = rows["k10"]
        fifteen = rows["k15"]
        twenty = rows["k20"]
        ten_examples = tuple(ten.metadata["example_indices"])
        fifteen_examples = tuple(fifteen.metadata["example_indices"])
        twenty_examples = tuple(twenty.metadata["example_indices"])
        if ten_examples != fifteen_examples[:10]:
            raise ValueError(f"k10 is not a prefix of k15 for {unit_id}")
        if fifteen_examples != twenty_examples[:15]:
            raise ValueError(f"k15 is not a prefix of k20 for {unit_id}")
        parent_hash = ten.metadata["cardinality_parent_k10_prompt_hash"]
        if ten.prompt_hash != parent_hash:
            raise ValueError(f"k10 prompt does not match parent for {unit_id}")
        for trial in rows.values():
            if trial.source_text != ten.source_text:
                raise ValueError(f"Source differs across counts for {unit_id}")
            if trial.reference_text != ten.reference_text:
                raise ValueError(f"Reference differs across counts for {unit_id}")
        units_by_language[seen_unit_languages[unit_id]] += 1

    expected_languages = {row["code"] for row in plan["language_panel"]}
    if set(units_by_language) != expected_languages:
        raise ValueError("Language identities differ from the frozen panel")
    if any(count != 3 for count in units_by_language.values()):
        raise ValueError("Each language must contribute three paired verses")

    payload = {
        "status": "passed",
        "languages": len(expected_languages),
        "language_families": len(
            {row["family"] for row in plan["language_panel"]}
        ),
        "macroareas": sorted(
            {row["macroarea"] for row in plan["language_panel"]}
        ),
        "scripts": sorted({row["script"] for row in plan["language_panel"]}),
        "example_counts": [10, 15, 20],
        "paired_verses": len(rows_by_unit),
        "verses_per_language": dict(sorted(units_by_language.items())),
        "trials": len(trials),
        "smoke_calls": 3,
        "approved_examples_checked": sum(
            len(trial.metadata["example_indices"]) for trial in trials
        ),
        "parent_k10_prompts_verified": sum(
            1 for trial in trials if trial.arm == "k10"
        ),
        "nested_retrieval_units_verified": len(rows_by_unit),
        "validation_warnings": report["warnings"],
    }
    if payload["trials"] != int(plan["cost_control"]["planned_api_calls"]):
        raise ValueError("Generated call count differs from the frozen cost plan")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
