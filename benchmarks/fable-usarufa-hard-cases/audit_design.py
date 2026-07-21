#!/usr/bin/env python3
"""Audit the intentionally tiny Fable hard-case inspection."""

from __future__ import annotations

import json
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.experiment import load_experiment, validate_trials


def main() -> None:
    benchmark = Path(__file__).parent.resolve()
    _, context, trials = load_experiment(benchmark)
    validation = validate_trials(context, trials)
    allowed_single_arm = "A comparative benchmark needs at least two arms"
    errors = [error for error in validation["errors"] if error != allowed_single_arm]
    if errors:
        raise ValueError(errors)
    plan = context.plan.data
    parent = plan["prompt_parent"]
    parent_path = (benchmark / parent["trials_file"]).resolve()
    if file_sha256(parent_path) != parent["trials_sha256"]:
        raise ValueError("Prompt parent changed")
    parent_rows = [json.loads(line) for line in parent_path.read_text().splitlines()]
    parent_by_id = {row["trial_id"]: row for row in parent_rows}
    if len(trials) != 2 or {trial.metadata["verse_reference"] for trial in trials} != {
        "ACT 10:12",
        "REV 6:13",
    }:
        raise ValueError("Hard-case set changed")
    for trial in trials:
        parent_row = parent_by_id[trial.metadata["luna_parent_trial_id"]]
        serialized_messages = [
            {"role": message.role, "content": message.content}
            for message in trial.messages
        ]
        if serialized_messages != parent_row["messages"]:
            raise ValueError("Fable messages differ from the frozen Luna prompt")
        if trial.prompt_hash != parent_row["prompt_hash"]:
            raise ValueError("Fable prompt bytes differ from the Luna parent")
        if (
            trial.model != "anthropic/claude-fable-5"
            or trial.reasoning_effort != "low"
            or trial.temperature is not None
        ):
            raise ValueError("Fable execution contract changed")
    print(
        json.dumps(
            {
                "status": "passed",
                "calls": 2,
                "verses": [trial.metadata["verse_reference"] for trial in trials],
                "exact_parent_prompt_hashes": True,
                "model": "anthropic/claude-fable-5",
                "reasoning_effort": "low",
                "claim": "qualitative post-hoc case inspection only",
                "validation_warnings": [
                    *validation["warnings"],
                    "Intentional single-arm qualitative model extension.",
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
