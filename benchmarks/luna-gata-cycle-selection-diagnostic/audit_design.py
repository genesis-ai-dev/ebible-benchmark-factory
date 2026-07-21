#!/usr/bin/env python3
"""Offline audit for reference-free Gata'-English cycle scoring."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.experiment import load_experiment, validate_trials


def main() -> None:
    benchmark = Path(__file__).parent.resolve()
    _, context, trials = load_experiment(benchmark)
    validation = validate_trials(context, trials)
    if validation["errors"]:
        raise ValueError(validation["errors"])
    plan = context.plan.data
    parent = plan["candidate_parent"]
    parent_path = (benchmark / parent["trials_file"]).resolve()
    if file_sha256(parent_path) != parent["trials_sha256"]:
        raise ValueError("Parent candidate file changed")
    by_unit = defaultdict(dict)
    for trial in trials:
        by_unit[trial.unit_id][trial.arm] = trial
    expected = {
        "backtranslate_gold_20",
        "backtranslate_differential_lexicon",
    }
    if len(by_unit) != 10 or any(set(arms) != expected for arms in by_unit.values()):
        raise ValueError("Expected ten complete two-candidate units")
    for unit_id, arms in by_unit.items():
        first, second = arms.values()
        if first.metadata["reverse_example_indices"] != second.metadata["reverse_example_indices"]:
            raise ValueError(f"Reverse examples differ within unit: {unit_id}")
        for trial in arms.values():
            prompt = trial.messages[1].content
            if trial.reference_text in prompt:
                raise ValueError(f"Original English source leaked: {trial.trial_id}")
            if prompt.count("Backtranslate only this final Gata' candidate:") != 1:
                raise ValueError(f"Final candidate marker changed: {trial.trial_id}")
            if prompt.count("Example ") != 20:
                raise ValueError(f"Wrong reverse example count: {trial.trial_id}")
            if trial.metadata["parent_candidate"] not in prompt:
                raise ValueError(f"Candidate absent from prompt: {trial.trial_id}")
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
                "paired_units": len(by_unit),
                "backtranslation_calls": len(trials),
                "reverse_examples_per_call": 20,
                "original_english_sources_in_prompts": 0,
                "candidate_editing_allowed": False,
                "validation_warnings": validation["warnings"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
