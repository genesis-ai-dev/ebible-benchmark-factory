#!/usr/bin/env python3
"""Audit raw and agent executions for the confirmation study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from study import load_plan


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def searched_line_coverage(row: dict, required_lines: list[int]) -> set[int]:
    commands = [
        str(call.get("command") or "")
        for call in row.get("trace_summary", {}).get("tool_calls", [])
        if "search_examples.py" in str(call.get("command") or "")
    ]
    return {
        line_number
        for line_number in required_lines
        if any(str(line_number) in command for command in commands)
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_run", type=Path)
    parser.add_argument("agent_run", type=Path)
    args = parser.parse_args()
    raw_run = args.raw_run.expanduser().resolve()
    agent_run = args.agent_run.expanduser().resolve()
    plan = load_plan()
    raw_manifest = json.loads((raw_run / "manifest.json").read_text(encoding="utf-8"))
    agent_manifest = json.loads((agent_run / "manifest.json").read_text(encoding="utf-8"))
    exploration_compliance_required = bool(
        agent_manifest.get("exploration_compliance_required")
    )
    smoke = raw_manifest.get("smoke_language") or agent_manifest.get("smoke_language")
    if raw_manifest.get("smoke_language") != agent_manifest.get("smoke_language"):
        raise ValueError("Raw and agent runs differ on smoke/full status")
    raw = load_jsonl(raw_run / "trials.jsonl")
    agents = load_jsonl(agent_run / "sessions.jsonl")
    expected_codes = (
        {smoke}
        if smoke
        else {row["code"] for row in plan["language_panel"]}
    )
    expected_raw = len(expected_codes) * 3
    required_lines = [int(value) for value in plan["frozen_panel"]["line_numbers"]]
    issues = []
    if len(raw) != expected_raw:
        issues.append(f"expected {expected_raw} raw trials; got {len(raw)}")
    if len(agents) != len(expected_codes):
        issues.append(f"expected {len(expected_codes)} agent sessions; got {len(agents)}")
    if {row["metadata"]["language_code"] for row in raw} != expected_codes:
        issues.append("raw language panel differs")
    if {row["language_code"] for row in agents} != expected_codes:
        issues.append("agent language panel differs")

    for row in raw:
        if row["completion"].get("error"):
            issues.append(f"{row['trial_id']}: raw completion failed")
        visible = "\n".join(message["content"] for message in row["messages"])
        if row["reference_text"] in visible:
            issues.append(f"{row['trial_id']}: held-out reference in prompt")
        if len(row["metadata"].get("example_indices", [])) != 10:
            issues.append(f"{row['trial_id']}: wrong raw example count")

    for row in agents:
        session = row["session_id"]
        if row.get("failure"):
            issues.append(f"{session}: {row['failure']}")
        coverage = searched_line_coverage(row, required_lines)
        if len(coverage) < 3:
            issues.append(
                f"{session}: BM25 search did not cover every required line "
                f"({sorted(coverage)})"
            )
        if not row.get("exploration_evidence", {}).get("valid"):
            issues.append(f"{session}: invalid exploration evidence")
        if row.get("input_mutations"):
            issues.append(f"{session}: input mutation")
        if row.get("command_policy_violations"):
            issues.append(f"{session}: command policy violation")
        attempts = int(row.get("attempts_executed", 1))
        if attempts not in {1, 2}:
            issues.append(f"{session}: invalid attempt count {attempts}")
        if attempts == 2:
            summaries = row.get("attempt_summaries", [])
            first = summaries[0] if summaries else {}
            failure = str(first.get("failure") or "")
            permitted = bool(
                first.get("timed_out")
                or first.get("returncode")
                or failure.startswith("invalid final payload:")
                or (
                    exploration_compliance_required
                    and not first.get("exploration_evidence_valid", False)
                )
            )
            if not permitted:
                issues.append(f"{session}: retry did not meet frozen trigger")

    raw_units = {row["unit_id"] for row in raw}
    agent_units = {
        translation["task_id"]
        for row in agents
        for translation in row.get("translations", [])
    }
    if raw_units != agent_units:
        issues.append("raw and agent unit IDs differ")
    payload = {
        "status": "passed" if not issues else "failed",
        "smoke": bool(smoke),
        "raw_run_id": raw_run.name,
        "agent_run_id": agent_run.name,
        "languages": len(expected_codes),
        "raw_translations": len(raw),
        "agent_translations": sum(len(row.get("translations", [])) for row in agents),
        "raw_failures": sum(bool(row["completion"].get("error")) for row in raw),
        "agent_failed_sessions": sum(bool(row.get("failure")) for row in agents),
        "agent_retried_sessions": sum(
            int(row.get("attempts_executed", 1)) > 1 for row in agents
        ),
        "agent_valid_evidence_records": sum(
            bool(row.get("exploration_evidence", {}).get("valid")) for row in agents
        ),
        "agent_search_invocations": sum(
            int(row.get("search_invocations", 0)) for row in agents
        ),
        "agent_required_search_line_coverage": sum(
            len(searched_line_coverage(row, required_lines)) for row in agents
        ),
        "input_mutations": sum(bool(row.get("input_mutations")) for row in agents),
        "command_policy_violations": sum(
            bool(row.get("command_policy_violations")) for row in agents
        ),
        "issues": issues,
        "stopping_rule": plan["stopping_rule"],
    }
    name = "smoke_gate.json" if smoke else "integrity_audit.json"
    (agent_run / name).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
