#!/usr/bin/env python3
"""Offline leakage, selection, recomputation, and prompt audit."""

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
    if len(evaluation_sources) != 10 or evaluation_sources.intersection(excluded_sources):
        raise ValueError("Normalized source leakage in fresh split")

    selection = json.loads(
        (benchmark / plan["frozen_inputs"]["selection_manifest"]["file"])
        .resolve()
        .read_text(encoding="utf-8")
    )
    genres = Counter(row["genre"] for row in selection["rows"])
    if genres != Counter({genre: 2 for genre in selection["allocation"]}):
        raise ValueError("Genre allocation changed")

    by_unit = defaultdict(dict)
    for trial in trials:
        by_unit[trial.unit_id][trial.arm] = trial
    if len(by_unit) != 10 or any(
        set(arms) != {"gold_20", "differential_lexicon"}
        for arms in by_unit.values()
    ):
        raise ValueError("Expected ten complete paired units")
    for unit_id, arms in by_unit.items():
        baseline = arms["gold_20"]
        treatment = arms["differential_lexicon"]
        if baseline.metadata["example_indices"] != treatment.metadata["example_indices"]:
            raise ValueError(f"Few-shot examples differ: {unit_id}")
        if "Repeated differential corpus signal:" in baseline.messages[1].content:
            raise ValueError(f"Signal leaked into baseline: {unit_id}")
        if treatment.messages[1].content.count("Repeated differential corpus signal:") != 1:
            raise ValueError(f"Signal missing or duplicated: {unit_id}")
        if baseline.reference_text in baseline.messages[1].content:
            raise ValueError(f"Baseline target leaked: {unit_id}")
        if treatment.reference_text in treatment.messages[1].content:
            raise ValueError(f"Treatment target leaked: {unit_id}")
        entry = treatment.metadata["lexicon_entries"][0]
        if (
            entry["positive_document_frequency"] < 3
            or entry["control_rate"] > 0.25
            or entry["global_precision"] < 0.50
            or entry["mean_query_positive_similarity"] < 0.08
            or entry["score"] < 0.90
        ):
            raise ValueError(f"Entry fails frozen confidence gate: {unit_id}")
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
                "one_repeated_differential_entry_per_unit": True,
                "evaluation_targets_used_for_selection_or_prompting": 0,
                "validation_warnings": validation["warnings"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
