#!/usr/bin/env python3
"""Build every project offline and verify the frozen leakage boundary."""

from __future__ import annotations

import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from ebiblebench.agent_harness import find_reference_leaks, project_file_manifest

from project import ARMS, MANIFEST_IGNORES, build_project, frozen_tasks, load_plan


def main() -> None:
    plan = load_plan()
    tasks = frozen_tasks(plan)
    counts = Counter()
    file_counts = {}
    with tempfile.TemporaryDirectory(prefix="agentic-translation-audit-") as temporary:
        root = Path(temporary)
        for language in plan["language_panel"]:
            code = language["code"]
            for arm in ARMS:
                project = root / arm / code
                manifest = build_project(project, arm, code, plan=plan)
                references = {
                    task["task_id"]: task["reference_text"] for task in tasks[code]
                }
                leaks = find_reference_leaks(project, references)
                if leaks:
                    raise ValueError(leaks)
                if manifest["files"] != project_file_manifest(
                    project, ignored_parts=MANIFEST_IGNORES
                ):
                    raise ValueError(f"Project manifest is not stable for {arm}/{code}")
                if arm == "codex_project":
                    for task in tasks[code]:
                        completed = subprocess.run(
                            [
                                "python3",
                                "tools/search_examples.py",
                                "--line-number",
                                str(task["line_number"]),
                                "--top-k",
                                "3",
                            ],
                            cwd=project,
                            text=True,
                            capture_output=True,
                            check=False,
                        )
                        if completed.returncode:
                            raise ValueError(
                                f"Search tool failed for {task['task_id']}: "
                                f"{completed.stderr.strip()}"
                            )
                        rows = json.loads(completed.stdout)
                        if len(rows) != 3 or any(
                            row["line_number"] == task["line_number"] for row in rows
                        ):
                            raise ValueError(f"Bad retrieval output for {task['task_id']}")
                counts[arm] += 1
                file_counts[f"{arm}/{code}"] = len(manifest["files"])
    print(
        json.dumps(
            {
                "status": "passed",
                "sessions": sum(counts.values()),
                "sessions_by_arm": dict(counts),
                "languages": len(tasks),
                "translations": sum(len(rows) for rows in tasks.values()) * len(ARMS),
                "translations_per_session": 3,
                "held_out_reference_leaks": 0,
                "search_tool_verified_for_tasks": sum(len(rows) for rows in tasks.values()),
                "project_file_counts": file_counts,
                "model": plan["execution"]["model"],
                "reasoning_effort": plan["execution"]["reasoning_effort"],
                "network": "disabled",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
