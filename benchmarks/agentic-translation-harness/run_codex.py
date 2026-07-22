#!/usr/bin/env python3
"""Run one isolated Codex session per language and evidence arm."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from ebiblebench.agent_harness import (
    project_file_manifest,
    sha256_file,
    summarize_codex_events,
    validate_translation_payload,
    write_json,
)
from ebiblebench.metrics import TranslationScorer
from ebiblebench.sampling import stable_seed

from project import (
    ARMS,
    BENCHMARK,
    MANIFEST_IGNORES,
    PROJECT_ROOT,
    build_project,
    frozen_tasks,
    load_plan,
)


DEFAULT_CODEX = Path("/Applications/ChatGPT.app/Contents/Resources/codex")
PROMPT = (
    "Complete the translation project described in AGENTS.md and TASK.md. "
    "Inspect the available evidence and use local tools as instructed. Finish all "
    "three assigned translations in this one session. Return only the required "
    "structured final response."
)


def _codex_binary(argument: str | None) -> Path:
    if argument:
        path = Path(argument).expanduser().resolve()
    elif shutil.which("codex"):
        path = Path(shutil.which("codex") or "").resolve()
    else:
        path = DEFAULT_CODEX
    if not path.is_file():
        raise FileNotFoundError(f"Codex CLI not found: {path}")
    return path


def _safe_environment() -> dict[str, str]:
    allowed = {
        "HOME",
        "PATH",
        "SHELL",
        "TMPDIR",
        "USER",
        "LOGNAME",
        "LANG",
        "LC_ALL",
        "TERM",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
    }
    return {key: value for key, value in os.environ.items() if key in allowed}


def _command(
    codex: Path,
    project: Path,
    plan: dict,
    *,
    initial_prompt: str | None = None,
    ephemeral: bool = True,
    output_schema: bool = True,
    output_last_message: str = "final.json",
) -> list[str]:
    execution = plan["execution"]
    runner = project / ".runner"
    command = [
        str(codex),
        "exec",
        "--ignore-user-config",
        "--ignore-rules",
        "--skip-git-repo-check",
        "--json",
        "--color",
        "never",
        "--model",
        execution["model"],
        "--cd",
        str(project),
        "--output-last-message",
        str(runner / output_last_message),
        "--disable",
        "apps",
        "--disable",
        "remote_plugin",
        "--disable",
        "memories",
        "--disable",
        "multi_agent",
        "-c",
        'default_permissions=":workspace"',
        "-c",
        'approval_policy="never"',
        "-c",
        'web_search="disabled"',
        "-c",
        'shell_environment_policy.inherit="core"',
        "-c",
        f'model_reasoning_effort="{execution["reasoning_effort"]}"',
        "-c",
        f'model_verbosity="{execution["model_verbosity"]}"',
    ]
    if ephemeral:
        command.insert(5, "--ephemeral")
    if output_schema:
        command[command.index("--output-last-message"):command.index("--output-last-message")] = [
            "--output-schema",
            str(project / "output_schema.json"),
        ]
    command.append(initial_prompt or PROMPT)
    return command


def _resume_command(
    codex: Path,
    project: Path,
    plan: dict,
    *,
    thread_id: str,
    prompt: str,
) -> list[str]:
    execution = plan["execution"]
    runner = project / ".runner"
    return [
        str(codex),
        "exec",
        "resume",
        "--ignore-user-config",
        "--ignore-rules",
        "--skip-git-repo-check",
        "--json",
        "--model",
        execution["model"],
        "--output-schema",
        str(project / "output_schema.json"),
        "--output-last-message",
        str(runner / "final.json"),
        "--disable",
        "apps",
        "--disable",
        "remote_plugin",
        "--disable",
        "memories",
        "--disable",
        "multi_agent",
        "-c",
        'default_permissions=":workspace"',
        "-c",
        'approval_policy="never"',
        "-c",
        'web_search="disabled"',
        "-c",
        'shell_environment_policy.inherit="core"',
        "-c",
        f'model_reasoning_effort="{execution["reasoning_effort"]}"',
        "-c",
        f'model_verbosity="{execution["model_verbosity"]}"',
        thread_id,
        prompt,
    ]


def _audit_commands(summary: dict, project: Path, corpus_root: Path) -> list[str]:
    violations = []
    network_terms = ("curl ", "wget ", "http://", "https://", "ssh ", "nc ")
    forbidden_roots = (str(corpus_root), str(PROJECT_ROOT))
    for call in summary["tool_calls"]:
        command = str(call.get("command") or "")
        lowered = command.casefold()
        if any(term in lowered for term in network_terms):
            violations.append(f"network command: {command}")
        scrubbed = command.replace(str(project), "<PROJECT>")
        if any(root in scrubbed for root in forbidden_roots):
            violations.append(f"external project/corpus path: {command}")
    return violations


def _zero_rows(tasks: list[dict], scorer: TranslationScorer) -> list[dict]:
    return [
        {
            "task_id": task["task_id"],
            "line_number": task["line_number"],
            "verse_reference": task["verse_reference"],
            "source_text": task["source_text"],
            "reference_text": task["reference_text"],
            "translated_text": "",
            "metrics": scorer.sentence("", task["reference_text"]),
        }
        for task in tasks
    ]


def run_session(
    *,
    arm: str,
    code: str,
    run_dir: Path,
    work_root: Path,
    codex: Path,
    plan: dict,
    tasks_by_language: dict[str, list[dict]],
    initial_prompt: str | None = None,
    continuation_prompt: str | None = None,
    research_gate_path: str | None = None,
) -> dict:
    project = work_root / arm / code
    manifest = build_project(project, arm, code, plan=plan)
    before = project_file_manifest(project, ignored_parts=MANIFEST_IGNORES)
    runner = project / ".runner"
    runner.mkdir()
    launch_prompt = initial_prompt or PROMPT
    prompt_path = run_dir / "initial_prompts" / f"{arm}-{code}.txt"
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.write_text(launch_prompt, encoding="utf-8")
    staged = continuation_prompt is not None
    command = _command(
        codex,
        project,
        plan,
        initial_prompt=launch_prompt,
        ephemeral=not staged,
        output_schema=not staged,
        output_last_message="research.txt" if staged else "final.json",
    )
    started = time.monotonic()
    timed_out = False
    research_phase = None
    phase_failure = ""
    try:
        completed = subprocess.run(
            command,
            cwd=project,
            env=_safe_environment(),
            text=True,
            capture_output=True,
            timeout=int(plan["execution"]["timeout_seconds"]),
            check=False,
        )
        returncode = completed.returncode
        stdout = completed.stdout
        stderr = completed.stderr
    except subprocess.TimeoutExpired as error:
        timed_out = True
        returncode = 124
        stdout = error.stdout if isinstance(error.stdout, str) else ""
        stderr = error.stderr if isinstance(error.stderr, str) else ""
    if staged:
        research_elapsed = time.monotonic() - started
        research_stdout = stdout
        research_stderr = stderr
        research_events = []
        for line in research_stdout.splitlines():
            try:
                research_events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        thread_id = next(
            (
                str(event["thread_id"])
                for event in research_events
                if event.get("type") == "thread.started" and event.get("thread_id")
            ),
            "",
        )
        gate_valid = bool(
            not research_gate_path or (project / research_gate_path).is_file()
        )
        research_trace_path = (
            run_dir / "research_traces" / f"{arm}-{code}.jsonl"
        )
        research_trace_path.parent.mkdir(parents=True, exist_ok=True)
        research_trace_path.write_text(research_stdout, encoding="utf-8")
        research_phase = {
            "returncode": returncode,
            "timed_out": timed_out,
            "elapsed_seconds": research_elapsed,
            "thread_id": thread_id,
            "gate_path": research_gate_path,
            "gate_valid": gate_valid,
            "trace_sha256": sha256_file(research_trace_path),
        }
        if timed_out:
            phase_failure = "research phase timeout"
        elif returncode:
            phase_failure = f"research phase exited {returncode}"
        elif not thread_id:
            phase_failure = "research phase did not return a thread id"
        elif not gate_valid:
            phase_failure = f"research phase did not create {research_gate_path}"
        else:
            command = _resume_command(
                codex,
                project,
                plan,
                thread_id=thread_id,
                prompt=continuation_prompt,
            )
            continuation_started = time.monotonic()
            continuation_timed_out = False
            try:
                completed = subprocess.run(
                    command,
                    cwd=project,
                    env=_safe_environment(),
                    text=True,
                    capture_output=True,
                    timeout=int(plan["execution"]["timeout_seconds"]),
                    check=False,
                )
                returncode = completed.returncode
                continuation_stdout = completed.stdout
                continuation_stderr = completed.stderr
            except subprocess.TimeoutExpired as error:
                continuation_timed_out = True
                returncode = 124
                continuation_stdout = (
                    error.stdout if isinstance(error.stdout, str) else ""
                )
                continuation_stderr = (
                    error.stderr if isinstance(error.stderr, str) else ""
                )
            timed_out = continuation_timed_out
            stdout = research_stdout + continuation_stdout
            stderr = research_stderr + continuation_stderr
            research_phase["continuation_elapsed_seconds"] = (
                time.monotonic() - continuation_started
            )
        if phase_failure:
            stdout = research_stdout
            stderr = research_stderr
    elapsed = time.monotonic() - started
    trace_path = run_dir / "traces" / f"{arm}-{code}.jsonl"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text(stdout, encoding="utf-8")
    events = []
    unparsed_trace_lines = []
    for line in stdout.splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            if line.strip():
                unparsed_trace_lines.append(line)
    trace_summary = summarize_codex_events(events)
    after = project_file_manifest(project, ignored_parts=MANIFEST_IGNORES)
    input_mutations = sorted(
        path for path in set(before) | set(after) if before.get(path) != after.get(path)
    )
    final_path = runner / "final.json"
    raw_final = final_path.read_text(encoding="utf-8") if final_path.exists() else ""
    tasks = tasks_by_language[code]
    scorer = TranslationScorer()
    failure = ""
    parsed = []
    if phase_failure:
        failure = phase_failure
    elif timed_out:
        failure = "session timeout"
    elif returncode:
        failure = f"Codex exited {returncode}"
    else:
        try:
            payload = json.loads(raw_final)
            parsed = validate_translation_payload(payload, tasks)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            failure = f"invalid final payload: {error}"
    if input_mutations:
        failure = (failure + "; " if failure else "") + "agent-visible inputs changed"
    translations = _zero_rows(tasks, scorer)
    if parsed and not failure:
        parsed_by_line = {int(row["line_number"]): row for row in parsed}
        translations = []
        for task in tasks:
            translated = str(parsed_by_line[task["line_number"]]["translation"])
            translations.append(
                {
                    "task_id": task["task_id"],
                    "line_number": task["line_number"],
                    "verse_reference": task["verse_reference"],
                    "source_text": task["source_text"],
                    "reference_text": task["reference_text"],
                    "translated_text": translated,
                    "metrics": scorer.sentence(translated, task["reference_text"]),
                }
            )
    corpus_root = Path(os.path.expandvars(plan["corpus"]["source_file"])).parent
    command_violations = _audit_commands(trace_summary, project, corpus_root)
    search_invocations = sum(
        str(call.get("command") or "").count("search_examples.py")
        for call in trace_summary["tool_calls"]
    )
    write_json(
        run_dir / "project_manifests" / f"{arm}-{code}.json",
        manifest,
    )
    return {
        "session_id": f"{arm}|{code}",
        "arm": arm,
        "language_code": code,
        "language_name": tasks[0]["language_name"],
        "model": plan["execution"]["model"],
        "reasoning_effort": plan["execution"]["reasoning_effort"],
        "returncode": returncode,
        "timed_out": timed_out,
        "elapsed_seconds": elapsed,
        "failure": failure,
        "raw_final": raw_final,
        "stderr": stderr,
        "trace_sha256": sha256_file(trace_path),
        "initial_prompt_sha256": sha256_file(prompt_path),
        "initial_prompt_characters": len(launch_prompt),
        "research_phase": research_phase,
        "trace_summary": trace_summary,
        "unparsed_trace_lines": unparsed_trace_lines,
        "input_manifest_before": before,
        "input_manifest_after": after,
        "input_mutations": input_mutations,
        "command_policy_violations": command_violations,
        "search_invocations": search_invocations,
        "translations": translations,
    }


def _version(codex: Path) -> str:
    completed = subprocess.run(
        [str(codex), "--version"],
        env=_safe_environment(),
        text=True,
        capture_output=True,
        check=True,
    )
    return completed.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-language", choices=["aii", "lif", "gaq", "usa", "mpj", "kgk", "tzo", "wbi"])
    parser.add_argument(
        "--session",
        action="append",
        metavar="ARM:LANGUAGE",
        help="Run a named post-hoc diagnostic session; may be repeated",
    )
    parser.add_argument("--workers", type=int)
    parser.add_argument("--codex-bin")
    parser.add_argument("--results-root", type=Path, default=PROJECT_ROOT / "benchmark_results" / "agentic-translation-harness")
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    if not args.yes:
        raise SystemExit("Refusing agent sessions without explicit --yes")
    if args.smoke_language and args.session:
        raise ValueError("--smoke-language and --session are mutually exclusive")
    plan = load_plan()
    tasks = frozen_tasks(plan)
    codex = _codex_binary(args.codex_bin)
    version = _version(codex)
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
    run_id = f"{prefix}{stamp}-codex-luna-agentic"
    run_dir = args.results_root.expanduser().resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    work_root = (
        args.work_root.expanduser().resolve() / run_id
        if args.work_root
        else Path("/private/tmp/ebible-agentic-translation-projects") / run_id
    )
    work_root.mkdir(parents=True, exist_ok=False)
    random.Random(stable_seed(20260722, run_id)).shuffle(sessions)
    manifest = {
        "status": "running",
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "smoke_language": args.smoke_language,
        "diagnostic_sessions": args.session or [],
        "plan_sha256": sha256_file(BENCHMARK / "plan.yaml"),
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
    output = run_dir / "sessions.jsonl"
    workers = args.workers or int(plan["execution"]["workers"])
    results = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                run_session,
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
                        "translations": _zero_rows(tasks[code], TranslationScorer()),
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
