#!/usr/bin/env python3
"""Offline audit for the frozen model-only Fable judge screen."""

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
    parent = plan["prompt_parent"]
    parent_path = (benchmark / parent["trials_file"]).resolve()
    if file_sha256(parent_path) != parent["trials_sha256"]:
        raise ValueError("Frozen prompt parent changed")
    parent_rows = [
        json.loads(line)
        for line in parent_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    parent_by_target = {
        int(row["metadata"]["target_index"]): row for row in parent_rows
    }

    positions = Counter()
    for trial in trials:
        parent_row = parent_by_target[int(trial.metadata["target_index"])]
        if trial.prompt_hash != parent_row["prompt_hash"]:
            raise ValueError(f"Prompt changed for {trial.unit_id}")
        if [message.__dict__ for message in trial.messages] != parent_row["messages"]:
            raise ValueError(f"Message bytes changed for {trial.unit_id}")
        if (
            trial.model != "anthropic/claude-fable-5"
            or trial.reasoning_effort != "low"
            or trial.temperature is not None
            or trial.output_tag != "choice"
        ):
            raise ValueError(f"Fable judge contract changed for {trial.unit_id}")
        if trial.reference_text in trial.messages[1].content:
            raise ValueError(f"Gold target leaked for {trial.unit_id}")
        mapping = trial.metadata["label_to_candidate"]
        for label, candidate in mapping.items():
            positions[(label, int(candidate))] += 1

    if len(trials) != 10 or max(positions.values()) - min(positions.values()) > 1:
        raise ValueError("Expected ten trials with the inherited near-balanced schedule")
    if len(trials) != int(plan["cost_control"]["planned_api_calls"]):
        raise ValueError("Generated call count differs from the frozen cost plan")

    print(
        json.dumps(
            {
                "status": "passed",
                "judge_calls": len(trials),
                "model": "anthropic/claude-fable-5",
                "reasoning_effort": "low",
                "byte_identical_parent_prompts": len(trials),
                "gold_targets_in_prompts": 0,
                "label_candidate_position_counts": {
                    f"{label}:{candidate}": count
                    for (label, candidate), count in sorted(positions.items())
                },
                "validation_warnings": validation["warnings"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
