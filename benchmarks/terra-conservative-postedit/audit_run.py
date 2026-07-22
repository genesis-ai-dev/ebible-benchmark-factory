#!/usr/bin/env python3
"""Audit conservative post-edit smoke or full runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ebiblebench.agent_harness import write_json

from design import baseline_rows, load_design


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("review_run", type=Path)
    parser.add_argument("agent_run", type=Path)
    args = parser.parse_args()
    review = load_jsonl(args.review_run / "trials.jsonl")
    agents = load_jsonl(args.agent_run / "sessions.jsonl")
    review_manifest = json.loads((args.review_run / "manifest.json").read_text())
    agent_manifest = json.loads((args.agent_run / "manifest.json").read_text())
    forced_revision = review_manifest.get("arm") == "forced_review_terra"
    if forced_revision != (agent_manifest.get("arm") == "forced_agent_terra"):
        raise ValueError("Review and agent runs use different revision policies")
    smoke = bool(review_manifest.get("smoke_language") or agent_manifest.get("smoke_language"))
    expected_languages = 1 if smoke else 12
    expected_translations = expected_languages * 3
    baseline = {row["unit_id"]: row for row in baseline_rows()}
    issues = []
    if len(review) != expected_translations:
        issues.append("review translation count mismatch")
    if len(agents) != expected_languages:
        issues.append("agent session count mismatch")
    if review_manifest.get("baseline_trials_sha256") != load_design()["baseline"]["trials_sha256"]:
        issues.append("review baseline hash mismatch")
    if agent_manifest.get("baseline_trials_sha256") != load_design()["baseline"]["trials_sha256"]:
        issues.append("agent baseline hash mismatch")
    for row in review:
        if row.get("completion", {}).get("error"):
            issues.append(f"review failure: {row['unit_id']}")
        visible = "\n".join(message["content"] for message in row["messages"])
        if row["reference_text"] in visible:
            issues.append(f"review reference leak: {row['unit_id']}")
        if row["metadata"]["baseline_draft"] != baseline[row["unit_id"]]["translated_text"]:
            issues.append(f"review draft mismatch: {row['unit_id']}")
        if forced_revision and (
            row["translated_text"] == row["metadata"]["baseline_draft"]
            or row.get("completion", {}).get("error", "").startswith(
                "Mandatory revision"
            )
        ):
            issues.append(f"mandatory review did not change draft: {row['unit_id']}")
    required = {27157, 27023, 24201}
    for session in agents:
        code = session["language_code"]
        if session.get("failure"):
            issues.append(f"agent failure: {code}: {session['failure']}")
        if not session.get("postedit_evidence", {}).get("valid"):
            issues.append(f"invalid evidence: {code}")
        behavior = session.get("postedit_evidence", {}).get("behavior", [])
        if len(behavior) != 3 or not all(row.get("compliant") for row in behavior):
            issues.append(f"keep/revise behavior mismatch: {code}")
        if forced_revision and any(
            row.get("decision") != "revise" or not row.get("changed")
            for row in behavior
        ):
            issues.append(f"mandatory agent revision missing: {code}")
        if session.get("input_mutations"):
            issues.append(f"input mutation: {code}")
        if session.get("command_policy_violations"):
            issues.append(f"command policy violation: {code}")
        commands = "\n".join(
            str(call.get("command") or "")
            for call in session.get("trace_summary", {}).get("tool_calls", [])
        )
        if any(
            f"--line-number {line}" not in commands
            for line in required
        ):
            issues.append(f"required search coverage missing: {code}")
    project_manifests = list(args.agent_run.glob("attempts/attempt-*/project_manifests/*.json"))
    if len(project_manifests) < expected_languages:
        issues.append("missing project manifests")
    for path in project_manifests:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("reference_leaks"):
            issues.append(f"project reference leak: {path.name}")
    payload = {
        "status": "passed" if not issues else "failed",
        "smoke": smoke,
        "forced_revision": forced_revision,
        "review_run_id": args.review_run.name,
        "agent_run_id": args.agent_run.name,
        "languages": expected_languages,
        "review_translations": len(review),
        "agent_translations": sum(len(row.get("translations", [])) for row in agents),
        "review_failures": sum(bool(row.get("completion", {}).get("error")) for row in review),
        "agent_failed_sessions": sum(bool(row.get("failure")) for row in agents),
        "agent_retried_sessions": sum(row.get("attempts_executed", 1) > 1 for row in agents),
        "valid_evidence_records": sum(bool(row.get("postedit_evidence", {}).get("valid")) for row in agents),
        "keep_decisions": sum(
            item.get("decision") == "keep"
            for row in agents
            for item in row.get("postedit_evidence", {}).get("behavior", [])
        ),
        "revise_decisions": sum(
            item.get("decision") == "revise"
            for row in agents
            for item in row.get("postedit_evidence", {}).get("behavior", [])
        ),
        "issues": issues,
    }
    name = "smoke_gate.json" if smoke else "integrity_audit.json"
    write_json(args.agent_run / name, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
