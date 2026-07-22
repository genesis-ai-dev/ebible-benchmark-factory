#!/usr/bin/env python3
"""Run conservative draft-aware Terra agent projects."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from ebiblebench.agent_harness import sha256_file, write_json
from ebiblebench.metrics import TranslationScorer

from design import (
    AGENT_ARM,
    FORCED_AGENT_ARM,
    HARNESS,
    HERE,
    PROJECT_ROOT,
    agent_continuation_prompt,
    agent_initial_prompt,
    base_plan,
    baseline_path,
    build_agent_project,
    forced_agent_continuation_prompt,
    forced_agent_initial_prompt,
    forced_prompt_signature,
    load_design,
    prompt_signature,
    tasks_with_drafts,
)

sys.path.insert(0, str(HARNESS))
import run_codex as base_runner


def evidence_record(
    project: Path,
    tasks: list[dict],
    result: dict | None = None,
    *,
    forced_revision: bool = False,
) -> dict:
    path = project / ".runner" / "postedit_evidence.json"
    if not path.is_file():
        return {"valid": False, "error": "missing .runner/postedit_evidence.json"}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("tasks")
        if not isinstance(rows, list) or len(rows) != len(tasks):
            raise ValueError("tasks must contain exactly three records")
        expected = {int(task["line_number"]): task for task in tasks}
        normalized = []
        for row in rows:
            line = int(row["line_number"])
            if line not in expected:
                raise ValueError(f"unexpected line {line}")
            decision = str(row["decision"]).casefold()
            defects = row.get("defects")
            supporting = row.get("supporting_lines")
            semantic = str(row.get("semantic_check") or "").strip()
            if decision not in {"keep", "revise"}:
                raise ValueError(f"invalid decision for line {line}")
            if forced_revision and decision != "revise":
                raise ValueError(f"mandatory revision received {decision} for line {line}")
            if not isinstance(defects, list) or not isinstance(supporting, list):
                raise ValueError(f"invalid evidence lists for line {line}")
            if not semantic:
                raise ValueError(f"missing semantic check for line {line}")
            if decision == "keep" and defects:
                raise ValueError(f"keep decision has defects for line {line}")
            if decision == "revise" and (not defects or not supporting):
                raise ValueError(f"revise decision lacks support for line {line}")
            normalized.append(
                {
                    "line_number": line,
                    "decision": decision,
                    "defects": defects,
                    "supporting_lines": [int(value) for value in supporting],
                    "semantic_check": semantic,
                }
            )
        if {row["line_number"] for row in normalized} != set(expected):
            raise ValueError("evidence line set mismatch")
        behavior = []
        if result and not result.get("failure"):
            translations = {
                int(row["line_number"]): row["translated_text"]
                for row in result.get("translations", [])
            }
            for row in normalized:
                task = expected[row["line_number"]]
                changed = translations.get(row["line_number"]) != task["baseline_draft"]
                compliant = (row["decision"] == "revise") == changed
                behavior.append(
                    {
                        "line_number": row["line_number"],
                        "decision": row["decision"],
                        "changed": changed,
                        "compliant": compliant,
                    }
                )
            if not all(row["compliant"] for row in behavior):
                raise ValueError("final output contradicts keep/revise decisions")
        return {
            "valid": True,
            "error": "",
            "sha256": sha256_file(path),
            "tasks": sorted(normalized, key=lambda row: row["line_number"]),
            "behavior": sorted(behavior, key=lambda row: row["line_number"]),
        }
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        return {"valid": False, "error": str(error)}


def run_language(
    code: str,
    run_dir: Path,
    work_root: Path,
    codex: Path,
    plan: dict,
    tasks_by_language: dict[str, list[dict]],
    forced_revision: bool,
) -> dict:
    attempts = []
    selected = None
    for attempt in (1, 2):
        attempt_run = run_dir / "attempts" / f"attempt-{attempt}"
        attempt_run.mkdir(parents=True, exist_ok=True)
        attempt_work = work_root / f"attempt-{attempt}"
        tasks = tasks_by_language[code]
        language = tasks[0]["language_name"]
        arm = FORCED_AGENT_ARM if forced_revision else AGENT_ARM
        result = base_runner.run_session(
            arm=arm,
            code=code,
            run_dir=attempt_run,
            work_root=attempt_work,
            codex=codex,
            plan=plan,
            tasks_by_language=tasks_by_language,
            initial_prompt=(
                forced_agent_initial_prompt(language, tasks)
                if forced_revision
                else agent_initial_prompt(language, tasks)
            ),
            continuation_prompt=(
                forced_agent_continuation_prompt(language, tasks)
                if forced_revision
                else agent_continuation_prompt(language, tasks)
            ),
            research_gate_path=".runner/postedit_evidence.json",
        )
        project = attempt_work / arm / code
        evidence = evidence_record(
            project, tasks, result, forced_revision=forced_revision
        )
        result["postedit_evidence"] = evidence
        result["attempt"] = attempt
        if not evidence["valid"]:
            result["failure"] = (
                (result.get("failure") + "; ") if result.get("failure") else ""
            ) + f"invalid postedit evidence: {evidence['error']}"
        attempts.append(result)
        if not result.get("failure") and not result.get("timed_out") and not result.get("returncode"):
            selected = result
            break
    selected = selected or attempts[-1]
    selected = dict(selected)
    selected["attempts_executed"] = len(attempts)
    selected["selected_attempt"] = selected["attempt"]
    selected["attempt_summaries"] = [
        {
            "attempt": row["attempt"],
            "failure": row.get("failure", ""),
            "returncode": row.get("returncode"),
            "timed_out": row.get("timed_out"),
            "trace_sha256": row.get("trace_sha256"),
            "postedit_evidence_valid": row.get("postedit_evidence", {}).get("valid", False),
        }
        for row in attempts
    ]
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-language")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--codex-bin")
    parser.add_argument("--forced-revision", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    if not args.yes:
        raise SystemExit("Pass --yes after reviewing the preregistration")
    plan = base_plan()
    tasks = tasks_with_drafts()
    languages = [row["code"] for row in plan["language_panel"]]
    if args.smoke_language:
        if args.smoke_language not in languages:
            raise ValueError(f"Unknown language: {args.smoke_language}")
        languages = [args.smoke_language]
    rng = random.Random(20260724)
    rng.shuffle(languages)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    treatment = "terra-forced-agent" if args.forced_revision else "terra-conservative-agent"
    run_id = f"{'smoke-' if args.smoke_language else ''}{stamp}-{treatment}"
    result_folder = "forced-agent-review" if args.forced_revision else "agent-review"
    run_dir = PROJECT_ROOT / "benchmark_results" / "terra-conservative-postedit" / result_folder / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    work_root = Path("/private/tmp/ebible-terra-conservative-postedit") / run_id
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True)
    codex = Path(args.codex_bin).expanduser().resolve() if args.codex_bin else base_runner._codex_binary(None)
    base_runner.build_project = build_agent_project
    design = load_design()
    arm = FORCED_AGENT_ARM if args.forced_revision else AGENT_ARM
    manifest = {
        "status": "running",
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "arm": arm,
        "smoke_language": args.smoke_language,
        "model": design["models"]["agent_review"],
        "reasoning_effort": "none",
        "plan_sha256": hashlib.sha256((HERE / "plan.yaml").read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256(
            (
                HERE
                / (
                    "FORCED_POSTEDIT_PROTOCOL.md"
                    if args.forced_revision
                    else "POSTEDIT_PROTOCOL.md"
                )
            ).read_bytes()
        ).hexdigest(),
        "baseline_trials": str(baseline_path()),
        "baseline_trials_sha256": design["baseline"]["trials_sha256"],
        "prompt_signature": (
            forced_prompt_signature() if args.forced_revision else prompt_signature()
        ),
        "forced_revision_extension_sha256": (
            hashlib.sha256((HERE / "forced_revision_extension.yaml").read_bytes()).hexdigest()
            if args.forced_revision
            else None
        ),
        "forced_revision_enforcement_sha256": (
            hashlib.sha256(
                (HERE / "forced_revision_enforcement.yaml").read_bytes()
            ).hexdigest()
            if args.forced_revision
            else None
        ),
        "forced_revision_enforcement_v2_sha256": (
            hashlib.sha256(
                (HERE / "forced_revision_enforcement_v2.yaml").read_bytes()
            ).hexdigest()
            if args.forced_revision
            else None
        ),
        "codex_binary": str(codex),
        "codex_binary_sha256": sha256_file(codex),
        "codex_version": base_runner._version(codex),
        "languages": languages,
        "workers": args.workers,
        "work_root": str(work_root),
        "retry_policy": "Retry once only for structural failure, invalid evidence, or keep/revise-output inconsistency; never for translation score or content quality.",
    }
    write_json(run_dir / "manifest.json", manifest)
    results = []
    output = run_dir / "sessions.jsonl"
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                run_language,
                code,
                run_dir,
                work_root,
                codex,
                plan,
                tasks,
                args.forced_revision,
            ): code
            for code in languages
        }
        with output.open("a", encoding="utf-8") as handle:
            for future in as_completed(futures):
                code = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    result = {
                        "session_id": f"{arm}|{code}",
                        "arm": arm,
                        "language_code": code,
                        "failure": f"runner exception: {type(error).__name__}: {error}",
                        "attempts_executed": 1,
                        "selected_attempt": 1,
                        "attempt_summaries": [],
                        "postedit_evidence": {"valid": False, "error": "runner exception"},
                        "translations": base_runner._zero_rows(tasks[code], TranslationScorer()),
                    }
                results.append(result)
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                print(
                    f"[{len(results)}/{len(languages)}] {code}: "
                    f"{'failed: ' + result['failure'] if result.get('failure') else 'complete'} "
                    f"(attempt {result.get('selected_attempt', 1)})",
                    flush=True,
                )
    manifest.update(
        {
            "status": "complete",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "completed_sessions": len(results),
            "failed_sessions": sum(bool(row.get("failure")) for row in results),
            "retried_sessions": sum(row.get("attempts_executed", 1) > 1 for row in results),
        }
    )
    write_json(run_dir / "manifest.json", manifest)
    print(run_dir)


if __name__ == "__main__":
    main()
