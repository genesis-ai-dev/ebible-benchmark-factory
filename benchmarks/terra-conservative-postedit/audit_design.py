#!/usr/bin/env python3
"""Audit the frozen draft-aware post-edit prompts before calls."""

from __future__ import annotations

import hashlib
import json

from ebiblebench.agent_harness import write_json

from design import (
    HERE,
    agent_continuation_prompt,
    agent_initial_prompt,
    baseline_path,
    baseline_rows,
    prompt_signature,
    review_trials,
    tasks_with_drafts,
)


def main() -> None:
    rows = baseline_rows()
    review = review_trials()
    tasks = tasks_with_drafts()
    issues = []
    for trial in review:
        visible = "\n".join(message.content for message in trial.messages)
        if trial.metadata["baseline_draft"] not in visible:
            issues.append(f"review missing draft: {trial.unit_id}")
        if trial.reference_text in visible:
            issues.append(f"review reference leak: {trial.unit_id}")
    agent_prompt_hashes = {}
    for code, language_tasks in tasks.items():
        language = language_tasks[0]["language_name"]
        initial = agent_initial_prompt(language, language_tasks)
        continuation = agent_continuation_prompt(language, language_tasks)
        visible = initial + continuation
        for task in language_tasks:
            if task["baseline_draft"] not in initial or task["baseline_draft"] not in continuation:
                issues.append(f"agent missing re-injected draft: {task['task_id']}")
            if task["reference_text"] in visible:
                issues.append(f"agent reference leak: {task['task_id']}")
        agent_prompt_hashes[code] = {
            "initial_sha256": hashlib.sha256(initial.encode()).hexdigest(),
            "continuation_sha256": hashlib.sha256(continuation.encode()).hexdigest(),
        }
    if len(rows) != 36 or len(review) != 36 or len(tasks) != 12:
        issues.append("panel cardinality mismatch")
    payload = {
        "status": "passed" if not issues else "failed",
        "issues": issues,
        "baseline_trials": str(baseline_path()),
        "baseline_trials_sha256": hashlib.sha256(baseline_path().read_bytes()).hexdigest(),
        "plan_sha256": hashlib.sha256((HERE / "plan.yaml").read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256((HERE / "POSTEDIT_PROTOCOL.md").read_bytes()).hexdigest(),
        "prompt_signature": prompt_signature(),
        "baseline_calls": len(rows),
        "review_calls": len(review),
        "agent_sessions": len(tasks),
        "agent_prompt_hashes": agent_prompt_hashes,
    }
    write_json(HERE / "design_audit.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
