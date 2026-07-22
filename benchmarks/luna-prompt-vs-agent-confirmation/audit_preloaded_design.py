#!/usr/bin/env python3
"""Prove that every launch prompt contains its raw comparator evidence."""

from __future__ import annotations

import hashlib
import json

from ebiblebench.agent_harness import sha256_file

from study import (
    HERE,
    cached_tasks_with_prompts,
    initial_agent_prompt,
    load_plan,
    raw_comparator_example_block,
)


def main() -> None:
    plan = load_plan()
    tasks = cached_tasks_with_prompts()
    rows = []
    for language in plan["language_panel"]:
        code = language["code"]
        prompt = initial_agent_prompt(
            language["name"],
            tasks[code],
            enforce_exploration=True,
            research_only=True,
        )
        for task in tasks[code]:
            example_block = raw_comparator_example_block(task)
            if prompt.count(example_block) != 1:
                raise ValueError(
                    f"Raw example block not embedded exactly once: {task['task_id']}"
                )
            if "Example 10:" not in example_block:
                raise ValueError(f"Incomplete raw top ten: {task['task_id']}")
            if task["reference_text"] in prompt:
                raise ValueError(f"Held-out reference leaked: {task['task_id']}")
        if not prompt.endswith(
            "the translations."
        ):
            raise ValueError(f"Mandatory exploration footer missing for {code}")
        rows.append(
            {
                "language_code": code,
                "tasks": len(tasks[code]),
                "raw_top_ten_blocks_embedded": len(tasks[code]),
                "prompt_characters": len(prompt),
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            }
        )
    payload = {
        "status": "passed",
        "languages": len(rows),
        "tasks": sum(row["tasks"] for row in rows),
        "raw_top_ten_blocks_embedded": sum(
            row["raw_top_ten_blocks_embedded"] for row in rows
        ),
        "reference_leaks": 0,
        "mandatory_exploration_footers": len(rows),
        "followup_sha256": sha256_file(HERE / "preloaded_followup.yaml"),
        "enforced_followup_sha256": sha256_file(
            HERE / "preloaded_enforced_followup.yaml"
        ),
        "phase_separated_followup_sha256": sha256_file(
            HERE / "preloaded_phase_separated_followup.yaml"
        ),
        "staged_followup_sha256": sha256_file(
            HERE / "preloaded_staged_followup.yaml"
        ),
        "terra_extension_sha256": sha256_file(
            HERE / "terra_staged_extension.yaml"
        ),
        "prompts": rows,
    }
    path = HERE / "preloaded_design_audit.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
