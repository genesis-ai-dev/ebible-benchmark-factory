#!/usr/bin/env python3
"""Offline split, context, and prompt audit."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from ebiblebench.corpus import file_sha256, normalize_text
from ebiblebench.experiment import load_experiment, validate_trials


def _indices(path: Path) -> list[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["indices"] if isinstance(payload, dict) else payload


def main() -> None:
    benchmark = Path(__file__).parent.resolve()
    project = benchmark.parent.parent
    _, context, trials = load_experiment(benchmark)
    validation = validate_trials(context, trials)
    if validation["errors"]:
        raise ValueError(validation["errors"])
    plan = context.plan.data
    for name, item in plan["frozen_inputs"].items():
        path = (benchmark / item["file"]).resolve()
        if file_sha256(path) != item["sha256"]:
            raise ValueError(f"Frozen input changed: {name}")
    provenance = json.loads(
        (benchmark / plan["frozen_inputs"]["provenance"]["file"])
        .resolve()
        .read_text(encoding="utf-8")
    )
    prior = set()
    for item in provenance["prior_evaluation_files"]:
        path = project / item["path"]
        if file_sha256(path) != item["sha256"]:
            raise ValueError(f"Prior evaluation file changed: {path}")
        prior.update(_indices(path))
    approved = set(context.approved_pool)
    evaluation = {unit.target_index for unit in context.units}
    if evaluation.intersection(approved | prior):
        raise ValueError("Fresh evaluation rows overlap approved or prior rows")
    excluded_sources = {
        normalize_text(context.corpus.source_lines[index])
        for index in approved | prior
        if 0 <= index < context.corpus.line_count
    }
    evaluation_sources = {
        normalize_text(context.corpus.source_lines[index]) for index in evaluation
    }
    if len(evaluation_sources) != 12 or evaluation_sources.intersection(excluded_sources):
        raise ValueError("Normalized source leakage in fresh split")
    selection = json.loads(
        (benchmark / plan["frozen_inputs"]["selection_manifest"]["file"])
        .resolve()
        .read_text(encoding="utf-8")
    )
    expected_genres = Counter(selection["allocation"])
    genres = Counter(row["genre"] for row in selection["rows"])
    if genres != expected_genres:
        raise ValueError("Genre allocation changed")
    selected_by_index = {row["target_index"]: row for row in selection["rows"]}
    by_unit = defaultdict(dict)
    for trial in trials:
        by_unit[trial.unit_id][trial.arm] = trial
    expected_arms = {"gold_20", "source_window_3"}
    if len(by_unit) != 12 or any(set(arms) != expected_arms for arms in by_unit.values()):
        raise ValueError("Expected twelve complete paired units")
    for unit_id, arms in by_unit.items():
        example_sets = {tuple(trial.metadata["example_indices"]) for trial in arms.values()}
        if len(example_sets) != 1:
            raise ValueError(f"Few-shot examples differ: {unit_id}")
        target_index = arms["gold_20"].metadata["target_index"]
        expected_indices = selected_by_index[target_index]["context_indices"]
        if arms["source_window_3"].metadata["source_context_indices"] != expected_indices:
            raise ValueError(f"Source window changed: {unit_id}")
        base_prompt = arms["gold_20"].messages[1].content
        treatment_prompt = arms["source_window_3"].messages[1].content
        if "English passage context" in base_prompt:
            raise ValueError(f"Context leaked into baseline: {unit_id}")
        if treatment_prompt.count("English passage context") != 1:
            raise ValueError(f"Context missing or duplicated: {unit_id}")
        if arms["gold_20"].reference_text in treatment_prompt:
            raise ValueError(f"Gata' evaluation target leaked: {unit_id}")
        for index in expected_indices:
            if context.corpus.source_lines[index].strip() not in treatment_prompt:
                raise ValueError(f"Neighbor source missing: {unit_id}:{index}")
        for trial in arms.values():
            if (
                trial.model != "openai/gpt-5.6-luna"
                or trial.reasoning_effort != "none"
                or trial.temperature is not None
                or trial.max_tokens != 768
            ):
                raise ValueError(f"Execution contract changed: {trial.trial_id}")
    if len(trials) != int(plan["cost_control"]["planned_api_calls"]):
        raise ValueError("Call count differs from frozen plan")
    print(
        json.dumps(
            {
                "status": "passed",
                "fresh_paired_units": len(by_unit),
                "calls": len(trials),
                "genre_allocation": dict(genres),
                "approved_overlap": 0,
                "prior_evaluation_overlap": 0,
                "normalized_source_overlap": 0,
                "same_twenty_examples": True,
                "gata_targets_in_prompts": 0,
                "source_neighbors_per_treatment": 6,
                "validation_warnings": validation["warnings"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
