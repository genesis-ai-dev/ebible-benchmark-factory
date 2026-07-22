"""Project construction and evidence validation for the exploration A/B."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import yaml


HERE = Path(__file__).resolve().parent
HARNESS = HERE.parent / "agentic-translation-harness"
sys.path.insert(0, str(HARNESS))

import project as base_project

from ebiblebench.agent_harness import (
    find_reference_leaks,
    project_file_manifest,
    sha256_file,
    write_json,
)


ARMS = ("standard_project", "deliberate_exploration")
PROTOCOL = HERE / "templates" / "EXPLORATION_PROTOCOL.md"


def study_plan() -> dict:
    return yaml.safe_load((HERE / "plan.yaml").read_text(encoding="utf-8"))


def execution_plan() -> dict:
    plan = json.loads(json.dumps(base_project.load_plan()))
    study = study_plan()
    plan["name"] = study["name"]
    plan["question"] = study["question"]
    plan["decision"] = study["decision"]
    plan["hypothesis"] = study["hypothesis"]
    plan["instruction_study"] = study
    return plan


def build_project(root: Path, arm: str, code: str, *, plan: dict) -> dict:
    if arm not in ARMS:
        raise ValueError(f"Unknown exploration arm: {arm}")
    manifest = base_project.build_project(
        root,
        "codex_project",
        code,
        plan=plan,
    )
    task_path = root / "TASK.md"
    if arm == "deliberate_exploration":
        protocol_text = PROTOCOL.read_text(encoding="utf-8")
        (root / "EXPLORATION_PROTOCOL.md").write_text(
            protocol_text,
            encoding="utf-8",
        )
        task_path.write_text(
            task_path.read_text(encoding="utf-8")
            + "\nYou must complete every step in `EXPLORATION_PROTOCOL.md` and write "
            + "the required `.runner/evidence.json` before returning translations.\n",
            encoding="utf-8",
        )
    manifest["base_project_arm"] = manifest["arm"]
    manifest["arm"] = arm
    manifest["instruction_protocol_sha256"] = (
        sha256_file(PROTOCOL) if arm == "deliberate_exploration" else None
    )
    tasks = base_project.frozen_tasks(plan)[code]
    leaks = find_reference_leaks(
        root,
        {task["task_id"]: task["reference_text"] for task in tasks},
    )
    if leaks:
        raise ValueError(f"Held-out reference leaked into exploration project: {leaks}")
    manifest["reference_leaks"] = leaks
    manifest["files"] = project_file_manifest(
        root,
        ignored_parts=base_project.MANIFEST_IGNORES,
    )
    write_json(root / "project_manifest.json", manifest)
    return manifest


def evidence_record(project: Path, tasks: list[dict]) -> dict:
    path = project / ".runner" / "evidence.json"
    if not path.exists():
        return {"valid": False, "error": "missing .runner/evidence.json"}
    raw = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(raw)
        rows = payload["tasks"]
        if not isinstance(rows, list) or len(rows) != len(tasks):
            raise ValueError("wrong task count")
        expected = {int(task["line_number"]) for task in tasks}
        observed = {int(row["line_number"]) for row in rows}
        if observed != expected:
            raise ValueError("line set differs")
        for row in rows:
            parallels = row.get("passage_or_parallel_lines")
            queries = row.get("concordance_queries")
            if not isinstance(parallels, list) or not parallels:
                raise ValueError("missing passage or parallel evidence")
            if not isinstance(queries, list) or not queries:
                raise ValueError("missing concordance evidence")
            if not str(row.get("conflicts_resolved", "")).strip():
                raise ValueError("missing conflict note")
            if not str(row.get("semantic_check", "")).strip():
                raise ValueError("missing semantic check")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        return {
            "valid": False,
            "error": f"invalid evidence record: {error}",
            "raw_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        }
    return {
        "valid": True,
        "error": "",
        "raw_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "tasks": rows,
    }
