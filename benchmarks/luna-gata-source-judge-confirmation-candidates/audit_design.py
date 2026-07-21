#!/usr/bin/env python3
"""Offline split and prompt audit for fresh Gata' candidates."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from ebiblebench.alignment import lexical_tokens
from ebiblebench.corpus import file_sha256, normalize_text
from ebiblebench.experiment import load_experiment, validate_trials


def _indices(path: Path) -> list[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["indices"] if isinstance(payload, dict) else payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark", nargs="?", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    benchmark = args.benchmark.expanduser().resolve()
    _, context, trials = load_experiment(benchmark)
    validation = validate_trials(context, trials)
    if validation["errors"]:
        raise ValueError(validation["errors"])
    plan = context.plan.data
    frozen = plan["frozen_inputs"]
    for name in ("evaluation_indices", "selection_manifest", "approved_indices"):
        item = frozen[name]
        path = (benchmark / item["file"]).resolve()
        if file_sha256(path) != item["sha256"]:
            raise ValueError(f"Frozen input changed: {name}")
    for item in frozen["preexisting_evaluation_indices"]:
        path = (benchmark / item["file"]).resolve()
        if file_sha256(path) != item["sha256"]:
            raise ValueError(f"Prior evaluation input changed: {path}")

    evaluation = set(_indices((benchmark / frozen["evaluation_indices"]["file"]).resolve()))
    approved = set(_indices((benchmark / frozen["approved_indices"]["file"]).resolve()))
    prior_evaluation = set()
    for item in frozen["preexisting_evaluation_indices"]:
        prior_evaluation.update(_indices((benchmark / item["file"]).resolve()))
    if len(evaluation) != 10 or evaluation.intersection(approved | prior_evaluation):
        raise ValueError("Fresh Gata' split overlaps approved or prior evaluation rows")
    excluded_norm = {
        normalize_text(context.corpus.source_lines[index])
        for index in approved | prior_evaluation
    }
    evaluation_norm = {
        normalize_text(context.corpus.source_lines[index]) for index in evaluation
    }
    if len(evaluation_norm) != 10 or evaluation_norm.intersection(excluded_norm):
        raise ValueError("Normalized English source leaks from prior data")

    manifest = json.loads(
        (benchmark / frozen["selection_manifest"]["file"]).resolve().read_text(
            encoding="utf-8"
        )
    )
    if {int(row["target_index"]) for row in manifest["rows"]} != evaluation:
        raise ValueError("Selection manifest and evaluation indices differ")
    genres = Counter(row["genre"] for row in manifest["rows"])
    if dict(genres) != manifest["allocation"]:
        raise ValueError("Genre allocation differs from selection manifest")
    for row in manifest["rows"]:
        record = context.corpus.record(int(row["target_index"]))
        words = len(lexical_tokens(record.source))
        if (
            row["source_text"] != record.source
            or row["reference"] != record.verse_reference
            or int(row["source_words"]) != words
            or not 6 <= words <= 35
        ):
            raise ValueError("Frozen source-only selection evidence changed")

    by_unit = defaultdict(dict)
    for trial in trials:
        by_unit[trial.unit_id][trial.arm] = trial
    expected = {"candidate_1", "candidate_2", "candidate_3"}
    if len(by_unit) != 10 or any(set(rows) != expected for rows in by_unit.values()):
        raise ValueError("Expected ten complete three-candidate units")
    for unit_id, rows in by_unit.items():
        candidates = [rows[f"candidate_{number}"] for number in (1, 2, 3)]
        if len({candidate.prompt_hash for candidate in candidates}) != 1:
            raise ValueError(f"Candidate prompts differ for {unit_id}")
        first = candidates[0]
        if any(
            candidate.source_text != first.source_text
            or candidate.reference_text != first.reference_text
            or candidate.model != "openai/gpt-5.6-luna"
            or candidate.reasoning_effort != "none"
            or candidate.temperature is not None
            or candidate.max_tokens != 768
            for candidate in candidates
        ):
            raise ValueError(f"Candidate controls differ for {unit_id}")

    payload = {
        "status": "passed",
        "language": "Gata'",
        "language_code": "gaq",
        "target_script": "Odia",
        "fresh_units": len(by_unit),
        "trials": len(trials),
        "identical_prompt_groups_verified": len(by_unit),
        "approved_overlap": 0,
        "all_prior_evaluation_overlap": 0,
        "normalized_source_overlap": 0,
        "genre_allocation": dict(genres),
        "validation_warnings": validation["warnings"],
    }
    if payload["trials"] != int(plan["cost_control"]["planned_api_calls"]):
        raise ValueError("Generated call count differs from frozen cost plan")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
