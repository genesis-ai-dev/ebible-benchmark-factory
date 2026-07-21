#!/usr/bin/env python3
"""Offline audit for the source-grounded candidate-judge screen."""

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
    parent = plan["candidate_parent"]
    parent_path = (benchmark / parent["trials_file"]).resolve()
    if file_sha256(parent_path) != parent["trials_sha256"]:
        raise ValueError("Frozen candidate parent changed")

    if len(trials) != 12 or {trial.arm for trial in trials} != {"source_grounded_judge"}:
        raise ValueError("Expected twelve judge trials")
    position_counts = Counter()
    for trial in trials:
        mapping = trial.metadata["label_to_candidate"]
        if set(mapping) != {"A", "B", "C"} or set(mapping.values()) != {1, 2, 3}:
            raise ValueError(f"Candidate permutation invalid for {trial.unit_id}")
        for label, candidate in mapping.items():
            position_counts[(label, candidate)] += 1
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
    if set(position_counts.values()) != {4}:
        raise ValueError("Candidate-label assignment is not exactly balanced")

    payload = {
        "status": "passed",
        "judge_calls": len(trials),
        "candidate_sets": len(context.units),
        "candidate_order_balanced": len(trials),
        "gold_targets_in_prompts": 0,
        "label_candidate_position_counts": {
            f"{label}:{candidate}": count
            for (label, candidate), count in sorted(position_counts.items())
        },
        "validation_warnings": validation["warnings"],
    }
    if payload["judge_calls"] != int(plan["cost_control"]["planned_api_calls"]):
        raise ValueError("Generated call count differs from frozen cost plan")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
