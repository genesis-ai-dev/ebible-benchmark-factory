#!/usr/bin/env python3
"""Audit allocation, isolation, searches, and treatment compliance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from study import ARMS, study_plan


def load_rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def completed_calls(row: dict) -> list[dict]:
    return [
        call
        for call in row.get("trace_summary", {}).get("tool_calls", [])
        if call.get("event") in {None, "item.completed"}
    ]


def searches(row: dict) -> int:
    return sum(
        str(call.get("command") or "").count("search_examples.py")
        for call in completed_calls(row)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.expanduser().resolve()
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    rows = load_rows(run / "sessions.jsonl")
    plan = study_plan()
    smoke = manifest.get("smoke_language")
    diagnostic = manifest.get("diagnostic_sessions", [])
    if diagnostic:
        expected = {tuple(value.split(":", 1)) for value in diagnostic}
    else:
        codes = {smoke} if smoke else {
            "aii", "lif", "gaq", "usa", "mpj", "kgk", "tzo", "wbi"
        }
        expected = {(arm, code) for code in codes for arm in ARMS}
    observed = {(row["arm"], row["language_code"]) for row in rows}
    issues = []
    if observed != expected or len(rows) != len(expected):
        issues.append("session allocation changed")
    for row in rows:
        session = row["session_id"]
        if row.get("failure"):
            issues.append(f"{session}: {row['failure']}")
        if row.get("input_mutations"):
            issues.append(f"{session}: input mutation")
        if row.get("command_policy_violations"):
            issues.append(f"{session}: command policy violation")
        if len(row.get("translations", [])) != 3:
            issues.append(f"{session}: not three translations")
        if searches(row) < 3:
            issues.append(f"{session}: fewer than three required BM25 searches")
        if row["arm"] == "deliberate_exploration" and not row.get(
            "exploration_evidence", {}
        ).get("valid"):
            issues.append(f"{session}: invalid exploration evidence")
    payload = {
        "status": "passed" if not issues else "failed",
        "run_id": manifest["run_id"],
        "smoke": bool(smoke),
        "diagnostic": bool(diagnostic),
        "sessions": len(rows),
        "translations": sum(len(row.get("translations", [])) for row in rows),
        "failed_sessions": sum(bool(row.get("failure")) for row in rows),
        "input_mutations": sum(bool(row.get("input_mutations")) for row in rows),
        "command_policy_violations": sum(
            len(row.get("command_policy_violations", [])) for row in rows
        ),
        "searches_by_arm": {
            arm: sum(searches(row) for row in rows if row["arm"] == arm)
            for arm in ARMS
        },
        "mean_completed_tool_calls_by_arm": {
            arm: sum(len(completed_calls(row)) for row in rows if row["arm"] == arm)
            / max(1, sum(row["arm"] == arm for row in rows))
            for arm in ARMS
        },
        "valid_evidence_records": sum(
            row.get("exploration_evidence", {}).get("valid", False)
            for row in rows
        ),
        "issues": issues,
        "stopping_rule": plan["stopping_rule"],
    }
    name = (
        "smoke_gate.json"
        if smoke
        else "diagnostic_audit.json"
        if diagnostic
        else "integrity_audit.json"
    )
    (run / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
