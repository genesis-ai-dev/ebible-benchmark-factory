#!/usr/bin/env python3
"""Run the explore-first Luna agent on the frozen fresh panel."""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from ebiblebench.agent_harness import sha256_file, write_json
from ebiblebench.metrics import TranslationScorer
from ebiblebench.sampling import stable_seed


HERE = Path(__file__).resolve().parent
HARNESS = HERE.parent / "agentic-translation-harness"
sys.path.insert(0, str(HARNESS))

import run_codex as base_runner

from study import (
    AGENT_ARM,
    PROJECT_ROOT,
    PROTOCOL,
    build_project,
    cached_tasks_with_prompts,
    evidence_record,
    initial_agent_prompt,
    load_plan,
)


def should_retry(result: dict, *, require_exploration: bool = False) -> bool:
    failure = str(result.get("failure") or "")
    return bool(
        result.get("timed_out")
        or result.get("returncode")
        or failure.startswith("invalid final payload:")
        or (
            require_exploration
            and not result.get("exploration_evidence", {}).get("valid")
        )
    )


def run_language(
    *,
    code: str,
    arm: str,
    run_dir: Path,
    work_root: Path,
    codex: Path,
    plan: dict,
    tasks_by_language: dict[str, list[dict]],
    preload_baseline: bool,
    require_exploration: bool,
    staged_research: bool,
) -> dict:
    attempts = []
    selected = None
    for attempt in (1, 2):
        attempt_run = run_dir / "attempts" / f"attempt-{attempt}"
        attempt_run.mkdir(parents=True, exist_ok=True)
        attempt_work = work_root / f"attempt-{attempt}"
        result = base_runner.run_session(
            arm=arm,
            code=code,
            run_dir=attempt_run,
            work_root=attempt_work,
            codex=codex,
            plan=plan,
            tasks_by_language=tasks_by_language,
            initial_prompt=(
                initial_agent_prompt(
                    tasks_by_language[code][0]["language_name"],
                    tasks_by_language[code],
                    enforce_exploration=require_exploration,
                    research_only=staged_research,
                )
                if preload_baseline
                else None
            ),
            continuation_prompt=(
                "The required research phase is complete in this same session. "
                "Now use the exact top-ten examples supplied at launch, your "
                "tool results, and `.runner/evidence.json` to produce the most "
                "faithful and idiomatic translations of all three assigned "
                "verses. Return only the required structured translation JSON."
                if staged_research
                else None
            ),
            research_gate_path=(
                ".runner/evidence.json" if staged_research else None
            ),
        )
        project = attempt_work / arm / code
        result["attempt"] = attempt
        result["exploration_evidence"] = evidence_record(
            project,
            tasks_by_language[code],
        )
        attempts.append(result)
        if not should_retry(result, require_exploration=require_exploration):
            selected = result
            break
    if selected is None:
        selected = attempts[-1] if require_exploration else attempts[0]
    selected = dict(selected)
    selected["attempts_executed"] = len(attempts)
    selected["selected_attempt"] = int(selected["attempt"])
    selected["attempt_summaries"] = [
        {
            "attempt": row["attempt"],
            "failure": row.get("failure", ""),
            "returncode": row.get("returncode"),
            "timed_out": row.get("timed_out"),
            "trace_sha256": row.get("trace_sha256"),
            "exploration_evidence_valid": bool(
                row.get("exploration_evidence", {}).get("valid")
            ),
        }
        for row in attempts
    ]
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-language")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--codex-bin")
    parser.add_argument("--model")
    parser.add_argument("--arm-key")
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--preload-baseline", action="store_true")
    parser.add_argument("--require-exploration-compliance", action="store_true")
    parser.add_argument("--staged-research", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    if not args.yes:
        raise SystemExit("Refusing agent sessions without explicit --yes")
    if args.require_exploration_compliance and not args.preload_baseline:
        raise SystemExit(
            "--require-exploration-compliance requires --preload-baseline"
        )
    if args.staged_research and not args.require_exploration_compliance:
        raise SystemExit(
            "--staged-research requires --require-exploration-compliance"
        )
    plan = load_plan()
    model = args.model or plan["execution"]["agent_model"]
    short_name = model.rsplit("/", 1)[-1].removeprefix("gpt-5.6-")
    agent_arm = args.arm_key or (
        AGENT_ARM if short_name == "luna" else f"agent_{short_name}"
    )
    plan = {
        **plan,
        "execution": {
            **plan["execution"],
            "model": model,
            "agent_model": model,
        },
    }
    tasks = cached_tasks_with_prompts()
    languages = [row["code"] for row in plan["language_panel"]]
    if args.smoke_language:
        if args.smoke_language not in languages:
            raise ValueError(f"Unknown smoke language: {args.smoke_language}")
        languages = [args.smoke_language]
    codex = base_runner._codex_binary(args.codex_bin)
    version = base_runner._version(codex)
    expected = plan["execution"]["codex_version_preregistered"]
    if expected not in version:
        raise ValueError(f"Codex CLI version changed: {version}")
    base_runner.build_project = lambda root, arm, code, *, plan: build_project(
        root,
        arm,
        code,
        plan=plan,
        preload_baseline=args.preload_baseline,
    )

    prefix = "smoke-" if args.smoke_language else ""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if args.staged_research:
        treatment = f"{short_name}-preloaded-staged-agent-confirmation"
    elif args.require_exploration_compliance:
        treatment = "luna-preloaded-enforced-agent-confirmation"
    elif args.preload_baseline:
        treatment = "luna-preloaded-agent-confirmation"
    else:
        treatment = "luna-agent-confirmation"
    run_id = f"{prefix}{stamp}-{treatment}"
    results_root = (
        args.results_root.expanduser().resolve()
        if args.results_root
        else PROJECT_ROOT
        / "benchmark_results"
        / "luna-prompt-vs-agent-confirmation"
        / (
            f"{short_name}-preloaded-staged-agent"
            if args.staged_research
            else "preloaded-enforced-agent"
            if args.require_exploration_compliance
            else "preloaded-agent"
            if args.preload_baseline
            else "agent"
        )
    )
    run_dir = results_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    work_root = (
        args.work_root.expanduser().resolve() / run_id
        if args.work_root
        else Path("/private/tmp/ebible-luna-agent-confirmation") / run_id
    )
    work_root.mkdir(parents=True, exist_ok=False)
    random.Random(stable_seed(20260723, run_id)).shuffle(languages)
    workers = args.workers or int(plan["execution"]["agent_workers"])
    manifest = {
        "status": "running",
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "smoke_language": args.smoke_language,
        "plan_sha256": sha256_file(HERE / "plan.yaml"),
        "protocol_sha256": sha256_file(PROTOCOL),
        "preloaded_followup_sha256": (
            sha256_file(HERE / "preloaded_followup.yaml")
            if args.preload_baseline
            else None
        ),
        "preloaded_design_audit_sha256": (
            sha256_file(HERE / "preloaded_design_audit.json")
            if args.preload_baseline
            else None
        ),
        "preloaded_enforced_followup_sha256": (
            sha256_file(HERE / "preloaded_enforced_followup.yaml")
            if args.require_exploration_compliance
            else None
        ),
        "preloaded_phase_separated_followup_sha256": (
            sha256_file(HERE / "preloaded_phase_separated_followup.yaml")
            if args.require_exploration_compliance
            else None
        ),
        "preloaded_staged_followup_sha256": (
            sha256_file(HERE / "preloaded_staged_followup.yaml")
            if args.staged_research
            else None
        ),
        "terra_staged_extension_sha256": (
            sha256_file(HERE / "terra_staged_extension.yaml")
            if short_name == "terra"
            else None
        ),
        "codex_binary": str(codex),
        "codex_binary_sha256": sha256_file(codex),
        "codex_version": version,
        "model": model,
        "arm": agent_arm,
        "reasoning_effort": plan["execution"]["reasoning_effort"],
        "languages": languages,
        "workers": workers,
        "automatic_retry": plan["execution"]["automatic_retry"],
        "baseline_examples_delivery": (
            "exact ordered top ten embedded in initial launch prompt"
            if args.preload_baseline
            else "retrieved by agent after launch"
        ),
        "exploration_compliance_required": args.require_exploration_compliance,
        "staged_research": args.staged_research,
        "exploration_compliance_retry": (
            "Retry once when .runner/evidence.json is missing or invalid; this "
            "is a treatment-integrity retry and never depends on translation "
            "content or metric score."
            if args.require_exploration_compliance
            else None
        ),
        "work_root": str(work_root),
        "command_contract": {
            "ephemeral": not args.staged_research,
            "same_session_resume": args.staged_research,
            "ignore_user_config": True,
            "ignore_rules": True,
            "permission_profile": ":workspace",
            "network_and_web": "disabled",
            "apps_plugins_memories_multi_agent": "disabled",
            "shell_environment": "core only",
        },
    }
    write_json(run_dir / "manifest.json", manifest)
    output = run_dir / "sessions.jsonl"
    results = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                run_language,
                code=code,
                arm=agent_arm,
                run_dir=run_dir,
                work_root=work_root,
                codex=codex,
                plan=plan,
                tasks_by_language=tasks,
                preload_baseline=args.preload_baseline,
                require_exploration=args.require_exploration_compliance,
                staged_research=args.staged_research,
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
                        "session_id": f"{agent_arm}|{code}",
                        "arm": agent_arm,
                        "language_code": code,
                        "failure": f"runner exception: {type(error).__name__}: {error}",
                        "attempts_executed": 1,
                        "selected_attempt": 1,
                        "attempt_summaries": [],
                        "exploration_evidence": {
                            "valid": False,
                            "error": "runner exception",
                        },
                        "translations": base_runner._zero_rows(
                            tasks[code], TranslationScorer()
                        ),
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
            "retried_sessions": sum(int(row.get("attempts_executed", 1)) > 1 for row in results),
        }
    )
    write_json(run_dir / "manifest.json", manifest)
    print(run_dir)


if __name__ == "__main__":
    main()
