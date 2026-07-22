#!/usr/bin/env python3
"""Audit mandatory-revision prompts before model calls."""

from __future__ import annotations

import hashlib
import json

from ebiblebench.agent_harness import write_json

from design import (
    HERE,
    forced_agent_continuation_prompt,
    forced_agent_initial_prompt,
    forced_prompt_signature,
    forced_review_trials,
    tasks_with_drafts,
)


def main() -> None:
    trials = forced_review_trials()
    tasks = tasks_with_drafts()
    issues = []
    for trial in trials:
        visible = "\n".join(message.content for message in trial.messages)
        if trial.metadata["baseline_draft"] not in visible:
            issues.append(f"review missing draft: {trial.unit_id}")
        if trial.reference_text in visible:
            issues.append(f"review reference leak: {trial.unit_id}")
        if "must differ" not in visible:
            issues.append(f"review missing mandatory-change contract: {trial.unit_id}")
    prompt_hashes = {}
    for code, language_tasks in tasks.items():
        language = language_tasks[0]["language_name"]
        initial = forced_agent_initial_prompt(language, language_tasks)
        continuation = forced_agent_continuation_prompt(language, language_tasks)
        visible = initial + continuation
        for task in language_tasks:
            if task["baseline_draft"] not in initial or task["baseline_draft"] not in continuation:
                issues.append(f"agent missing re-injected draft: {task['task_id']}")
            if task["reference_text"] in visible:
                issues.append(f"agent reference leak: {task['task_id']}")
        if "must differ" not in visible or 'decision: "revise"' not in visible:
            issues.append(f"agent missing mandatory-revision contract: {code}")
        prompt_hashes[code] = {
            "initial_sha256": hashlib.sha256(initial.encode()).hexdigest(),
            "continuation_sha256": hashlib.sha256(continuation.encode()).hexdigest(),
        }
    if len(trials) != 36 or len(tasks) != 12:
        issues.append("panel cardinality mismatch")
    payload = {
        "status": "passed" if not issues else "failed",
        "issues": issues,
        "extension_sha256": hashlib.sha256((HERE / "forced_revision_extension.yaml").read_bytes()).hexdigest(),
        "enforcement_amendment_sha256": hashlib.sha256(
            (HERE / "forced_revision_enforcement.yaml").read_bytes()
        ).hexdigest(),
        "enforcement_v2_amendment_sha256": hashlib.sha256(
            (HERE / "forced_revision_enforcement_v2.yaml").read_bytes()
        ).hexdigest(),
        "protocol_sha256": hashlib.sha256((HERE / "FORCED_POSTEDIT_PROTOCOL.md").read_bytes()).hexdigest(),
        "prompt_signature": forced_prompt_signature(),
        "review_calls": len(trials),
        "agent_sessions": len(tasks),
        "agent_prompt_hashes": prompt_hashes,
    }
    write_json(HERE / "forced_design_audit.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
