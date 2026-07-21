#!/usr/bin/env python3
"""Audit the frozen multilingual Luna self-assessment extension."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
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
    parent = plan["prompt_parent"]
    parent_path = (benchmark / parent["trials_file"]).resolve()
    if file_sha256(parent_path) != parent["trials_sha256"]:
        raise ValueError("Prompt parent changed")
    parent_rows = {
        row["trial_id"]: row
        for row in (
            json.loads(line)
            for line in parent_path.read_text(encoding="utf-8").splitlines()
            if line
        )
    }
    by_language = Counter(trial.metadata["language_code"] for trial in trials)
    by_slot = Counter(int(trial.metadata["shared_verse_slot"]) for trial in trials)
    expected_codes = {"aii", "lif", "gaq", "usa", "mpj", "kgk", "tzo", "wbi"}
    if set(by_language) != expected_codes or any(count != 5 for count in by_language.values()):
        raise ValueError("Sparse-language allocation changed")
    if by_slot != Counter({slot: 8 for slot in range(1, 6)}):
        raise ValueError("Shared-verse allocation changed")
    for trial in trials:
        parent_row = parent_rows[trial.metadata["parent_trial_id"]]
        if trial.messages[1].content != parent_row["messages"][1]["content"]:
            raise ValueError("Examples or final source differ from parent")
        if trial.messages[0].content.count("<quality_score>") != 1:
            raise ValueError("Quality schema missing from prompt")
        if trial.reference_text in "\n".join(message.content for message in trial.messages):
            raise ValueError("Held-out target reference leaked into prompt")
        if (
            trial.model != "openai/gpt-5.6-luna"
            or trial.reasoning_effort != "none"
            or trial.temperature is not None
            or trial.max_tokens != int(parent_row["max_tokens"]) + 96
        ):
            raise ValueError("Execution control changed")
        if trial.metadata["example_indices"] != parent_row["metadata"]["example_indices"]:
            raise ValueError("Retrieved examples differ from parent")
    print(
        json.dumps(
            {
                "status": "passed",
                "calls": len(trials),
                "languages": dict(sorted(by_language.items())),
                "shared_verse_slots": dict(sorted(by_slot.items())),
                "model": "openai/gpt-5.6-luna",
                "reasoning": "off",
                "examples_per_prompt": 20,
                "assessment_after_translation": True,
                "held_out_reference_in_prompt": False,
                "validation_warnings": validation["warnings"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
