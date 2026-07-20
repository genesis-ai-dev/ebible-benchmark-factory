#!/usr/bin/env python3
"""Confirm planned Claude prompts exactly match stored Qwen prompts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ebiblebench.experiment import load_experiment, validate_trials


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("qwen_run", type=Path)
    args = parser.parse_args()
    _, context, trials = load_experiment(args.benchmark)
    validation = validate_trials(context, trials)
    if validation["errors"]:
        raise ValueError(validation["errors"])
    planned = {trial.trial_id: trial for trial in trials}
    qwen_rows = [
        json.loads(line)
        for line in (args.qwen_run / "trials.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    qwen = {row["trial_id"]: row for row in qwen_rows if row["trial_id"] in planned}
    if set(planned) != set(qwen):
        raise ValueError("Planned Claude and stored Qwen trial IDs differ")
    for trial_id, trial in planned.items():
        row = qwen[trial_id]
        if trial.prompt_hash != row["prompt_hash"]:
            raise ValueError(f"Prompt hash differs: {trial_id}")
        if trial.source_text != row["source_text"]:
            raise ValueError(f"Source differs: {trial_id}")
        if trial.reference_text != row["reference_text"]:
            raise ValueError(f"Reference differs: {trial_id}")
        if list(trial.metadata["example_indices"]) != row["metadata"][
            "example_indices"
        ]:
            raise ValueError(f"Retrieved prefix differs: {trial_id}")
    print(
        json.dumps(
            {
                "status": "passed",
                "trials": len(planned),
                "units": len({trial.unit_id for trial in planned.values()}),
                "identical_prompt_hashes": len(planned),
                "only_planned_treatment": (
                    "requested model, runtime reasoning setting, and max completion cap"
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
