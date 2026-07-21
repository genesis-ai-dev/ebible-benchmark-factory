#!/usr/bin/env python3
"""Offline audit for the outcome-blind Gata' judge stage."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.experiment import load_experiment, validate_trials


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
    for key in ("candidate_parent", "format_recovery"):
        item = plan[key]
        path = (benchmark / item["trials_file" if key == "candidate_parent" else "file"]).resolve()
        expected = item["trials_sha256" if key == "candidate_parent" else "sha256"]
        if file_sha256(path) != expected:
            raise ValueError(f"Frozen {key} changed")

    if len(trials) != 10 or {trial.arm for trial in trials} != {"source_grounded_judge"}:
        raise ValueError("Expected ten judge trials")
    positions = Counter()
    recovered = 0
    for trial in trials:
        mapping = trial.metadata["label_to_candidate"]
        if set(mapping) != {"A", "B", "C"} or set(mapping.values()) != {1, 2, 3}:
            raise ValueError(f"Candidate permutation invalid for {trial.unit_id}")
        for label, candidate in mapping.items():
            positions[(label, candidate)] += 1
        recovered += bool(trial.metadata["format_recovery_used"])
        if trial.reference_text in trial.messages[1].content:
            raise ValueError(f"Gold target leaked for {trial.unit_id}")
        if (
            trial.output_tag != "choice"
            or trial.model != "openai/gpt-5.6-luna"
            or trial.reasoning_effort != "none"
            or trial.temperature is not None
        ):
            raise ValueError(f"Judge contract changed for {trial.unit_id}")
        for required in (
            "participant and semantic role",
            "Reject omissions",
            "unnecessary repetition",
            "merely longer answer",
        ):
            if required not in trial.messages[1].content:
                raise ValueError(f"Judge rubric changed for {trial.unit_id}")
    if max(positions.values()) - min(positions.values()) > 1:
        raise ValueError("Candidate-label schedule is not near-balanced")
    if recovered != 1:
        raise ValueError("Expected exactly one frozen format recovery")

    payload = {
        "status": "passed",
        "language": "Gata'",
        "judge_calls": len(trials),
        "candidate_sets": len(context.units),
        "candidate_order_near_balanced": True,
        "label_candidate_position_counts": {
            f"{label}:{candidate}": count
            for (label, candidate), count in sorted(positions.items())
        },
        "gold_targets_in_prompts": 0,
        "format_recoveries": recovered,
        "validation_warnings": validation["warnings"],
    }
    if payload["judge_calls"] != int(plan["cost_control"]["planned_api_calls"]):
        raise ValueError("Generated call count differs from frozen cost plan")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
