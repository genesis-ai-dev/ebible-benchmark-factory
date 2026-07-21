#!/usr/bin/env python3
"""Offline audit for the compact glossary-induction stage."""

from __future__ import annotations

import json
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
    for name, item in plan["frozen_inputs"].items():
        path = (benchmark / item["file"]).resolve()
        if file_sha256(path) != item["sha256"]:
            raise ValueError(f"Frozen input changed: {name}")
    for trial in trials:
        if trial.reference_text in trial.messages[1].content:
            raise ValueError(f"Evaluation target leaked: {trial.unit_id}")
        if trial.messages[1].content.count("WITH focus:") != 3:
            raise ValueError(f"Wrong positive count: {trial.unit_id}")
        if trial.messages[1].content.count("MATCHED WITHOUT focus:") != 3:
            raise ValueError(f"Wrong negative count: {trial.unit_id}")
        if (
            trial.model != "openai/gpt-5.6-luna"
            or trial.reasoning_effort != "none"
            or trial.temperature is not None
            or trial.max_tokens != 256
            or trial.output_tag != "glossary"
        ):
            raise ValueError(f"Execution contract changed: {trial.trial_id}")
    print(
        json.dumps(
            {
                "status": "passed",
                "units": len(context.units),
                "calls": len(trials),
                "contrasts_per_unit": 3,
                "evaluation_targets_in_prompts": 0,
                "selection_uses_target_text": False,
                "proposals_must_be_literal_positive_target_spans": True,
                "validation_warnings": validation["warnings"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
