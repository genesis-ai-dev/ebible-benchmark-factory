#!/usr/bin/env python3
"""Offline split, alternate-source, and prompt audit."""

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
    for name, item in plan["english_alternates"].items():
        if file_sha256(Path(item["file"])) != item["sha256"]:
            raise ValueError(f"English alternate changed: {name}")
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
    if genres != Counter(selection["allocation"]):
        raise ValueError("Genre allocation changed")
    by_unit = defaultdict(dict)
    for trial in trials:
        by_unit[trial.unit_id][trial.arm] = trial
    expected_arms = {"gold_20", "fbv_reference", "pev_paraphrase"}
    if len(by_unit) != 10 or any(set(arms) != expected_arms for arms in by_unit.values()):
        raise ValueError("Expected ten complete three-arm units")
    for unit_id, arms in by_unit.items():
        if len({tuple(trial.metadata["example_indices"]) for trial in arms.values()}) != 1:
            raise ValueError(f"Few-shot examples differ: {unit_id}")
        if "Additional English meaning reference" in arms["gold_20"].messages[1].content:
            raise ValueError(f"English alternate leaked into baseline: {unit_id}")
        for arm in ("fbv_reference", "pev_paraphrase"):
            prompt = arms[arm].messages[1].content
            if prompt.count("Additional English meaning reference") != 1:
                raise ValueError(f"English alternate missing or duplicated: {unit_id}:{arm}")
            if arms[arm].reference_text in prompt:
                raise ValueError(f"Gata' evaluation target leaked: {unit_id}:{arm}")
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
                "english_alternates": ["FBV", "PEV"],
                "validation_warnings": validation["warnings"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
