#!/usr/bin/env python3
"""Run contemporaneous standard-versus-deliberate project agents."""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
HARNESS = HERE.parent / "agentic-translation-harness"
sys.path.insert(0, str(HARNESS))

import project as base_project
import run_codex as base_runner

from ebiblebench.agent_harness import sha256_file, write_json
from ebiblebench.metrics import TranslationScorer
from ebiblebench.sampling import stable_seed

from study import ARMS, build_project, evidence_record, execution_plan


PROJECT_ROOT = HERE.parents[1]


def run_one(**kwargs) -> dict:
    result = base_runner.run_session(**kwargs)
    project = kwargs["work_root"] / kwargs["arm"] / kwargs["code"]
    if kwargs["arm"] == "deliberate_exploration":
        result["exploration_evidence"] = evidence_record(
            project,
            kwargs["tasks_by_language"][kwargs["code"]],
        )
    else:
        result["exploration_evidence"] = {
            "valid": False,
            "error": "not required for standard arm",
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-language", choices=["aii", "lif", "gaq", "usa", "mpj", "kgk", "tzo", "wbi"])
    parser.add_argument(
        "--session",
        action="append",
        metavar="ARM:LANGUAGE",
        help="Run a named post-hoc diagnostic session; may be repeated",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--codex-bin")
    parser.add_argument(
        "--results-root",
        type=Path,
        default=PROJECT_ROOT / "benchmark_results" / "agentic-exploration-instruction",
    )
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    if not args.yes:
        raise SystemExit("Refusing agent sessions without explicit --yes")
    if args.smoke_language and args.session:
        raise ValueError("--smoke-language and --session are mutually exclusive")
    plan = execution_plan()
    tasks = base_project.frozen_tasks(plan)
    codex = base_runner._codex_binary(args.codex_bin)
    version = base_runner._version(codex)
    expected_version = plan["execution"]["codex_version_preregistered"]
    if expected_version not in version:
        raise ValueError(f"Codex CLI version changed: {version}")
    language_codes = {row["code"] for row in plan["language_panel"]}
    if args.session:
        sessions = []
        for value in args.session:
            try:
                arm, code = value.split(":", 1)
            except ValueError as error:
                raise ValueError(f"Invalid session selector: {value}") from error
            if arm not in ARMS or code not in language_codes:
                raise ValueError(f"Unknown session selector: {value}")
            sessions.append((arm, code))
        if len(sessions) != len(set(sessions)):
            raise ValueError("Duplicate diagnostic session selector")
        prefix = "diagnostic-"
    else:
        codes = [args.smoke_language] if args.smoke_language else [
            row["code"] for row in plan["language_panel"]
        ]
        sessions = [(arm, code) for code in codes for arm in ARMS]
        prefix = "smoke-" if args.smoke_language else ""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{prefix}{stamp}-codex-luna-exploration"
    run_dir = args.results_root.expanduser().resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    work_root = (
        args.work_root.expanduser().resolve() / run_id
        if args.work_root
        else Path("/private/tmp/ebible-agentic-exploration-projects") / run_id
    )
    work_root.mkdir(parents=True, exist_ok=False)
    random.Random(stable_seed(20260722, run_id)).shuffle(sessions)
    manifest = {
        "status": "running",
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "smoke_language": args.smoke_language,
        "diagnostic_sessions": args.session or [],
        "study_plan_sha256": sha256_file(HERE / "plan.yaml"),
        "base_plan_sha256": sha256_file(HARNESS / "plan.yaml"),
        "protocol_sha256": sha256_file(HERE / "templates" / "EXPLORATION_PROTOCOL.md"),
        "codex_binary": str(codex),
        "codex_binary_sha256": sha256_file(codex),
        "codex_version": version,
        "model": plan["execution"]["model"],
        "reasoning_effort": plan["execution"]["reasoning_effort"],
        "sessions": [{"arm": arm, "language_code": code} for arm, code in sessions],
        "work_root": str(work_root),
        "command_contract": {
            "ephemeral": True,
            "ignore_user_config": True,
            "ignore_rules": True,
            "permission_profile": ":workspace",
            "network_and_web": "disabled",
            "apps_plugins_memories_multi_agent": "disabled",
            "shell_environment": "core only",
        },
    }
    write_json(run_dir / "manifest.json", manifest)
    base_runner.build_project = build_project
    output = run_dir / "sessions.jsonl"
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                run_one,
                arm=arm,
                code=code,
                run_dir=run_dir,
                work_root=work_root,
                codex=codex,
                plan=plan,
                tasks_by_language=tasks,
            ): (arm, code)
            for arm, code in sessions
        }
        with output.open("a", encoding="utf-8") as handle:
            for future in as_completed(futures):
                arm, code = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    result = {
                        "session_id": f"{arm}|{code}",
                        "arm": arm,
                        "language_code": code,
                        "failure": f"runner exception: {type(error).__name__}: {error}",
                        "exploration_evidence": {"valid": False, "error": "runner exception"},
                        "translations": base_runner._zero_rows(
                            tasks[code], TranslationScorer()
                        ),
                    }
                results.append(result)
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                print(
                    f"[{len(results)}/{len(sessions)}] {arm}/{code}: "
                    f"{'failed: ' + result['failure'] if result.get('failure') else 'complete'}",
                    flush=True,
                )
    manifest.update(
        {
            "status": "complete",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "completed_sessions": len(results),
            "failed_sessions": sum(bool(row.get("failure")) for row in results),
        }
    )
    write_json(run_dir / "manifest.json", manifest)
    print(run_dir)


if __name__ == "__main__":
    main()
