#!/usr/bin/env python3
"""Offline audit for the few-shot sparse-panel judge screen."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.experiment import load_experiment, validate_trials
from ebiblebench.prompts import flatten_messages

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import CANDIDATES, EXPECTED_UNITS, LABELS, MARKER, permutation_for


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

    if len(trials) != EXPECTED_UNITS or {trial.arm for trial in trials} != {
        "source_grounded_judge"
    }:
        raise ValueError("Expected forty judge trials")
    position_counts = Counter()
    gold_in_examples = 0
    for index, trial in enumerate(sorted(trials, key=lambda item: item.unit_id)):
        mapping = trial.metadata["label_to_candidate"]
        if set(mapping) != set(LABELS) or set(mapping.values()) != set(range(1, 9)):
            raise ValueError(f"Candidate permutation invalid for {trial.unit_id}")
        if tuple(mapping[label] for label in LABELS) != permutation_for(index):
            raise ValueError(f"Permutation schedule drifted for {trial.unit_id}")
        for label, candidate in mapping.items():
            position_counts[(label, candidate)] += 1
        prompt = flatten_messages(trial.messages)
        if MARKER in prompt:
            raise ValueError(f"Generator instruction marker leaked into {trial.unit_id}")
        if trial.metadata["few_shot_examples"] != 20:
            raise ValueError(f"Few-shot count changed for {trial.unit_id}")
        if "Relevant approved translation examples:" not in prompt:
            raise ValueError(f"Approved examples missing for {trial.unit_id}")
        if trial.reference_text in trial.messages[1].content.split("Candidate translations")[0]:
            gold_in_examples += 1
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
            "supported by the examples",
        ):
            if required not in trial.messages[1].content:
                raise ValueError(f"Judge rubric changed for {trial.unit_id}")
    if gold_in_examples:
        raise ValueError("Gold target leaked into approved examples")
    if set(position_counts.values()) != {5}:
        raise ValueError("Candidate-label assignment is not balanced")
    if CANDIDATES * len(LABELS) != len(position_counts):
        raise ValueError("Missing label-candidate pairs")

    payload = {
        "status": "passed",
        "judge_calls": len(trials),
        "candidate_sets": EXPECTED_UNITS,
        "few_shot_examples": 20,
        "gold_targets_in_examples": gold_in_examples,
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
