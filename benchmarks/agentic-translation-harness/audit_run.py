#!/usr/bin/env python3
"""Apply the preregistered smoke/full integrity gates to an agent run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ebiblebench.agent_harness import sha256_file

from project import BENCHMARK, ARMS, frozen_tasks, load_plan


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def completed_searches(row: dict) -> int:
    calls = row.get("trace_summary", {}).get("tool_calls", [])
    return sum(
        str(call.get("command") or "").count("search_examples.py")
        for call in calls
        if call.get("event") in {None, "item.completed"}
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.expanduser().resolve()
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    plan = load_plan()
    if manifest["plan_sha256"] != sha256_file(BENCHMARK / "plan.yaml"):
        raise ValueError("Plan changed after execution")
    rows = load_rows(run / "sessions.jsonl")
    smoke = manifest.get("smoke_language")
    diagnostic = manifest.get("diagnostic_sessions", [])
    if diagnostic:
        expected = {tuple(value.split(":", 1)) for value in diagnostic}
    else:
        expected_codes = {smoke} if smoke else {row["code"] for row in plan["language_panel"]}
        expected = {(arm, code) for code in expected_codes for arm in ARMS}
    observed = {(row["arm"], row["language_code"]) for row in rows}
    if observed != expected or len(rows) != len(expected):
        raise ValueError("Session allocation changed")
    issues = []
    for row in rows:
        if row.get("failure"):
            issues.append(f"{row['session_id']}: {row['failure']}")
        if row.get("input_mutations"):
            issues.append(f"{row['session_id']}: input mutation")
        if row.get("command_policy_violations"):
            issues.append(f"{row['session_id']}: command policy violation")
        if len(row.get("translations", [])) != 3:
            issues.append(f"{row['session_id']}: not three translations")
        if row["arm"] == "codex_project" and completed_searches(row) < 3:
            issues.append(f"{row['session_id']}: fewer than three required searches")
    payload = {
        "status": "passed" if not issues else "failed",
        "run_id": manifest["run_id"],
        "smoke": bool(smoke),
        "diagnostic": bool(diagnostic),
        "sessions": len(rows),
        "translations": sum(len(row.get("translations", [])) for row in rows),
        "failed_sessions": sum(bool(row.get("failure")) for row in rows),
        "project_search_invocations": sum(
            completed_searches(row)
            for row in rows
            if row["arm"] == "codex_project"
        ),
        "input_mutations": sum(bool(row.get("input_mutations")) for row in rows),
        "command_policy_violations": sum(
            len(row.get("command_policy_violations", [])) for row in rows
        ),
        "issues": issues,
    }
    audit_name = (
        "smoke_gate.json"
        if smoke
        else "diagnostic_audit.json"
        if diagnostic
        else "integrity_audit.json"
    )
    path = run / audit_name
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
