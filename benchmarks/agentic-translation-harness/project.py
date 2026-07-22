"""Build the frozen static and searchable language projects."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import yaml

from ebiblebench.agent_harness import (
    find_reference_leaks,
    mask_reference_duplicates,
    mask_target_lines,
    project_file_manifest,
    sha256_file,
    write_json,
    write_text_lines,
)


BENCHMARK = Path(__file__).resolve().parent
PROJECT_ROOT = BENCHMARK.parents[1]
ARMS = ("codex_static", "codex_project")
MANIFEST_IGNORES = (".runner", "__pycache__", "project_manifest.json")


def load_plan() -> dict:
    return yaml.safe_load((BENCHMARK / "plan.yaml").read_text(encoding="utf-8"))


def resolve_configured_path(value: str) -> Path:
    expanded = os.path.expandvars(value)
    if "$" in expanded:
        raise ValueError(f"Unresolved environment variable in path: {value}")
    return Path(expanded).expanduser().resolve()


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def frozen_tasks(plan: dict | None = None) -> dict[str, list[dict]]:
    plan = plan or load_plan()
    frozen = plan["frozen_panel"]
    luna_path = (BENCHMARK / frozen["luna_trials_file"]).resolve()
    original_path = (BENCHMARK / frozen["original_trials_file"]).resolve()
    if sha256_file(luna_path) != frozen["luna_trials_sha256"]:
        raise ValueError("Frozen Luna trial file changed")
    if sha256_file(original_path) != frozen["original_trials_sha256"]:
        raise ValueError("Frozen original panel trial file changed")
    luna_rows = load_jsonl(luna_path)
    original_rows = load_jsonl(original_path)
    originals = {
        (row["arm"], row["metadata"]["language_code"], row["line_number"]): row
        for row in original_rows
        if row["metadata"]["retrieved_example_count"] == 10
    }
    by_language: dict[str, list[dict]] = defaultdict(list)
    for row in luna_rows:
        if row["arm"] != "luna56" or row["metadata"]["retrieved_example_count"] != 10:
            continue
        code = row["metadata"]["language_code"]
        fable = originals[("fable", code, row["line_number"])]
        sonnet = originals[("sonnet", code, row["line_number"])]
        if row["messages"] != fable["messages"] or row["messages"] != sonnet["messages"]:
            raise ValueError(f"Stored comparator prompts differ for {code} line {row['line_number']}")
        by_language[code].append(
            {
                "task_id": f"{code}|line-{row['line_number']:05d}",
                "language_code": code,
                "language_name": row["metadata"]["language_name"],
                "target_index": int(row["metadata"]["target_index"]),
                "line_number": int(row["line_number"]),
                "verse_reference": row["metadata"]["verse_reference"],
                "source_text": row["source_text"],
                "reference_text": row["reference_text"],
                "static_messages": row["messages"],
                "example_indices": row["metadata"]["example_indices"],
                "raw_luna": row,
                "raw_fable": fable,
                "raw_sonnet": sonnet,
            }
        )
    expected_codes = [row["code"] for row in plan["language_panel"]]
    if set(by_language) != set(expected_codes):
        raise ValueError("Frozen task language panel changed")
    for code in expected_codes:
        by_language[code].sort(key=lambda row: row["line_number"])
        if len(by_language[code]) != 3:
            raise ValueError(f"Expected three tasks for {code}")
    return dict(by_language)


def _public_tasks(tasks: list[dict]) -> list[dict]:
    return [
        {
            "task_id": task["task_id"],
            "line_number": task["line_number"],
            "target_index": task["target_index"],
            "verse_reference": task["verse_reference"],
            "source_text": task["source_text"],
        }
        for task in tasks
    ]


def _write_static_prompts(root: Path, tasks: list[dict]) -> None:
    prompts = root / "prompts"
    prompts.mkdir()
    for task in tasks:
        sections = []
        for message in task["static_messages"]:
            sections.append(f"## {message['role'].title()} message\n\n{message['content']}")
        path = prompts / f"line-{task['line_number']:05d}.md"
        path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def _write_searchable_project(root: Path, plan: dict, code: str, tasks: list[dict]) -> dict:
    source = resolve_configured_path(plan["corpus"]["source_file"])
    target = resolve_configured_path(plan["corpus"]["target_files"][code])
    vref = resolve_configured_path(plan["corpus"]["verse_reference_file"])
    source_lines = source.read_text(encoding="utf-8").splitlines()
    target_lines = target.read_text(encoding="utf-8").splitlines()
    vref_lines = vref.read_text(encoding="utf-8").splitlines()
    if not (len(source_lines) == len(target_lines) == len(vref_lines)):
        raise ValueError(f"Parallel line counts differ for {code}")
    for task in tasks:
        index = int(task["target_index"])
        if source_lines[index].strip() != task["source_text"].strip():
            raise ValueError(f"Frozen source changed for {task['task_id']}")
        if target_lines[index].strip() != task["reference_text"].strip():
            raise ValueError(f"Frozen target changed for {task['task_id']}")
        if vref_lines[index].strip() != task["verse_reference"].strip():
            raise ValueError(f"Frozen verse reference changed for {task['task_id']}")
    corpus = root / "corpus"
    write_text_lines(corpus / "source.txt", source_lines)
    masked_targets = mask_target_lines(target_lines, tasks)
    masked_targets, duplicate_indices = mask_reference_duplicates(
        masked_targets,
        [task["reference_text"] for task in tasks],
    )
    write_text_lines(corpus / "target.masked.txt", masked_targets)
    write_text_lines(corpus / "vref.txt", vref_lines)
    library = root / "lib" / "ebiblebench"
    library.mkdir(parents=True)
    (library / "__init__.py").write_text(
        '"""Minimal frozen retrieval package for the agent project."""\n',
        encoding="utf-8",
    )
    for name in ("corpus.py", "retrieval.py"):
        shutil.copy2(PROJECT_ROOT / "src" / "ebiblebench" / name, library / name)
    tools = root / "tools"
    tools.mkdir()
    shutil.copy2(BENCHMARK / "templates" / "search_examples.py", tools / "search_examples.py")
    return {
        "source_path": str(source),
        "source_sha256": sha256_file(source),
        "target_path": str(target),
        "target_sha256": sha256_file(target),
        "vref_path": str(vref),
        "vref_sha256": sha256_file(vref),
        "line_count": len(source_lines),
        "visible_target_lines": sum(bool(line.strip()) for line in target_lines) - len(tasks),
        "additional_duplicate_lines_masked": [index + 1 for index in duplicate_indices],
    }


def build_project(root: Path, arm: str, code: str, *, plan: dict | None = None) -> dict:
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    plan = plan or load_plan()
    tasks = frozen_tasks(plan)[code]
    language = next(row for row in plan["language_panel"] if row["code"] == code)
    root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(BENCHMARK / "templates" / "AGENTS.md", root / "AGENTS.md")
    shutil.copy2(BENCHMARK / "output_schema.json", root / "output_schema.json")
    write_json(root / "tasks.json", _public_tasks(tasks))
    if arm == "codex_static":
        _write_static_prompts(root, tasks)
        evidence = (
            "For each row in tasks.json, read the matching prompts/line-NNNNN.md. "
            "Those files contain the exact ten approved examples used by the raw "
            "Luna benchmark. No additional parallel corpus is available. Use local "
            "shell or code tools if useful, then translate all three tasks."
        )
        corpus_provenance = None
    else:
        corpus_provenance = _write_searchable_project(root, plan, code, tasks)
        commands = "\n".join(
            f"python3 tools/search_examples.py --line-number {task['line_number']} --top-k 10"
            for task in tasks
        )
        evidence = (
            "The full parallel project is under corpus/. The three assigned target "
            "lines are redacted in target.masked.txt. Run the provided branching-BM25 "
            "search once for every assigned line using these commands, then inspect "
            "any additional corpus evidence you judge useful:\n\n```bash\n"
            f"{commands}\n```"
        )
    task_md = (
        f"# Translate three verses into {language['name']}\n\n"
        f"Target: {language['name']} (ISO {code}, {language['script']} script).\n\n"
        f"{evidence}\n\nReturn all three translations in the required final JSON schema.\n"
    )
    (root / "TASK.md").write_text(task_md, encoding="utf-8")
    references = {task["task_id"]: task["reference_text"] for task in tasks}
    leaks = find_reference_leaks(root, references)
    if leaks:
        raise ValueError(f"Held-out reference leaked into project: {leaks}")
    manifest = {
        "arm": arm,
        "language": language,
        "tasks": [
            {
                **public,
                "reference_sha256": hashlib.sha256(
                    tasks[index]["reference_text"].encode("utf-8")
                ).hexdigest(),
                "raw_prompt_sha256": hashlib.sha256(
                    json.dumps(
                        tasks[index]["static_messages"],
                        ensure_ascii=False,
                        sort_keys=True,
                    ).encode("utf-8")
                ).hexdigest(),
            }
            for index, public in enumerate(_public_tasks(tasks))
        ],
        "corpus_provenance": corpus_provenance,
        "reference_leaks": leaks,
        "files": project_file_manifest(root, ignored_parts=MANIFEST_IGNORES),
    }
    write_json(root / "project_manifest.json", manifest)
    return manifest
