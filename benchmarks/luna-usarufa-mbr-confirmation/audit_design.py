#!/usr/bin/env python3
"""Offline audit of the fresh Usarufa MBR confirmation design."""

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
    for name in (
        "evaluation_indices",
        "selection_manifest",
        "approved_indices",
        "historical_evaluation_indices",
        "discovery_evaluation_indices",
        "selection_implementation",
    ):
        item = frozen[name]
        path = (benchmark / item["file"]).resolve()
        if file_sha256(path) != item["sha256"]:
            raise ValueError(f"Frozen input changed: {name}")

    evaluation = set(_indices((benchmark / frozen["evaluation_indices"]["file"]).resolve()))
    approved = set(_indices((benchmark / frozen["approved_indices"]["file"]).resolve()))
    historical = set(
        _indices((benchmark / frozen["historical_evaluation_indices"]["file"]).resolve())
    )
    discovery = set(
        _indices((benchmark / frozen["discovery_evaluation_indices"]["file"]).resolve())
    )
    if len(evaluation) != 12 or evaluation.intersection(approved | historical | discovery):
        raise ValueError("Fresh evaluation split overlaps a frozen prior split")
    excluded_norm = {
        normalize_text(context.corpus.source_lines[index])
        for index in approved | historical | discovery
    }
    evaluation_norm = {
        normalize_text(context.corpus.source_lines[index]) for index in evaluation
    }
    if len(evaluation_norm) != 12 or evaluation_norm.intersection(excluded_norm):
        raise ValueError("Normalized source leakage across discovery/confirmation")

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
        index = int(row["target_index"])
        record = context.corpus.record(index)
        if row["source_text"] != record.source or row["reference"] != record.verse_reference:
            raise ValueError("Source-only selection evidence changed")
        source_words = len(lexical_tokens(record.source))
        if int(row["source_words"]) != source_words or not 6 <= source_words <= 35:
            raise ValueError("Source-length selection rule changed")

    by_unit = defaultdict(dict)
    for trial in trials:
        by_unit[trial.unit_id][trial.arm] = trial
    expected_arms = {"candidate_1", "candidate_2", "candidate_3"}
    if len(by_unit) != 12 or any(set(rows) != expected_arms for rows in by_unit.values()):
        raise ValueError("Expected twelve complete three-candidate units")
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
            for candidate in candidates
        ):
            raise ValueError(f"Candidate controls differ for {unit_id}")

    payload = {
        "status": "passed",
        "fresh_units": len(by_unit),
        "trials": len(trials),
        "candidates_per_unit": 3,
        "identical_prompt_groups_verified": len(by_unit),
        "approved_overlap": 0,
        "historical_overlap": 0,
        "discovery_overlap": 0,
        "normalized_source_overlap": 0,
        "genre_allocation": dict(genres),
        "selector_sha256": frozen["selection_implementation"]["sha256"],
        "validation_warnings": validation["warnings"],
    }
    if payload["trials"] != int(plan["cost_control"]["planned_api_calls"]):
        raise ValueError("Generated call count differs from frozen cost plan")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
