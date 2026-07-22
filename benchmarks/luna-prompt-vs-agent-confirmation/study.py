"""Frozen tasks, raw prompts, and projects for the confirmation study."""

from __future__ import annotations

import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import yaml

from ebiblebench.agent_harness import (
    find_reference_leaks,
    mask_reference_duplicates,
    mask_target_lines,
    project_file_manifest,
    sha256_file,
    write_json,
)
from ebiblebench.corpus import CorpusPair
from ebiblebench.models import Message, TrialSpec
from ebiblebench.retrieval import BranchingBM25


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
HARNESS = HERE.parent / "agentic-translation-harness"
EXPLORATION = HERE.parent / "agentic-exploration-instruction"
sys.path.insert(0, str(HARNESS))

import project as base_project


RAW_ARM = "prompted_luna"
AGENT_ARM = "agent_luna"
TERRA_AGENT_ARM = "agent_terra"
PROTOCOL = EXPLORATION / "templates" / "EXPLORATION_PROTOCOL.md"
SYSTEM_TEMPLATE = """You are an expert Bible translator working from English into {language}.
Use the approved example pairs to match the target translation's vocabulary, grammar, orthography, script, and style. Preserve every proposition, participant and semantic role, negation, number, quantity, time relation, quotation, and discourse relation. Do not explain your answer. Return exactly one translation wrapped in <translation> and </translation>."""
RAW_QUERY_SEPARATOR = "\n\nTranslate this next source verse:\n"


def raw_comparator_example_block(task: dict) -> str:
    raw_user = next(
        message["content"]
        for message in task["static_messages"]
        if message["role"] == "user"
    )
    examples, source = raw_user.rsplit(RAW_QUERY_SEPARATOR, 1)
    if source.strip() != task["source_text"].strip():
        raise ValueError(f"Raw comparator query changed for {task['task_id']}")
    return examples


def initial_agent_prompt(
    language: str,
    tasks: list[dict],
    *,
    enforce_exploration: bool = False,
    research_only: bool = False,
) -> str:
    """Put each raw comparator's exact top-ten block in the launch prompt."""

    sections = [
        f"You are translating three English Bible verses into {language}.",
        (
            "The exact ordered top-ten approved examples used by the raw prompted "
            "comparator are included below for every verse. They are already in "
            "your context before your first tool call. Treat them as the strong "
            "baseline evidence you must equal or improve upon."
        ),
        (
            "Do not merely re-run retrieval and stop. Complete the research "
            "workflow in AGENTS.md, TASK.md, and EXPLORATION_PROTOCOL.md using "
            "the full masked parallel corpus and local tools. Investigate "
            "immediate context, semantic parallels, and target-language "
            "concordances wherever they can make the eventual translations more "
            "faithful and idiomatic. This first turn is research only; do not "
            "translate or return translation JSON until the continuation turn."
            if research_only
            else "Do not merely re-run retrieval and stop. Complete the project "
            "in AGENTS.md and TASK.md, use the full masked parallel corpus and "
            "local tools to go above and beyond these supplied examples, and "
            "follow EXPLORATION_PROTOCOL.md. Investigate immediate context, "
            "semantic parallels, and target-language concordances wherever they "
            "can make the translations more faithful and idiomatic. Return all "
            "three translations in the required structured final response."
        ),
    ]
    for task in tasks:
        examples = raw_comparator_example_block(task)
        sections.append(
            f"# Baseline evidence for {task['verse_reference']} "
            f"(line {task['line_number']})\n\n"
            f"Source verse, held for translation after exploration:\n"
            f"{task['source_text']}\n\n{examples}"
        )
    if enforce_exploration:
        commands = "\n".join(
            f"python3 tools/search_examples.py --line-number "
            f"{task['line_number']} --top-k 10"
            for task in tasks
        )
        ending = (
            "Write `.runner/evidence.json` as required, then end this research "
            "turn without translating any verse. Reply only that the research "
            "phase is complete; the harness will resume this same session for "
            "the translations."
            if research_only
            else "Write `.runner/evidence.json` as required. Only after "
            "completing that tool-based exploration may you finalize all three "
            "translations."
        )
        sections.append(
            "# Phase one is mandatory: use the project before translating\n\n"
            "Do not return translation JSON yet. Begin by reading AGENTS.md, "
            "TASK.md, and EXPLORATION_PROTOCOL.md, then run all three commands:\n\n"
            f"```bash\n{commands}\n```\n\n"
            "Those commands only verify the supplied baseline. Continue beyond "
            "them with passage context, semantic parallels, and target-language "
            f"concordances for every verse. {ending}"
        )
    return "\n\n".join(sections)


def load_plan() -> dict:
    return yaml.safe_load((HERE / "plan.yaml").read_text(encoding="utf-8"))


def resolve_path(value: str) -> Path:
    return base_project.resolve_configured_path(value)


def raw_messages(language: str, examples: list, source: str) -> tuple[Message, Message]:
    sections = ["Relevant approved translation examples:"]
    for number, example in enumerate(examples, 1):
        sections.append(
            f"Example {number}:\nSource: {example.source}\n"
            f"Translation: {example.target}"
        )
    sections.append(f"Translate this next source verse:\n{source}")
    return (
        Message("system", SYSTEM_TEMPLATE.format(language=language)),
        Message("user", "\n\n".join(sections)),
    )


def frozen_tasks(plan: dict | None = None) -> dict[str, list[dict]]:
    plan = plan or load_plan()
    source_path = resolve_path(plan["corpus"]["source_file"])
    vref_path = resolve_path(plan["corpus"]["verse_reference_file"])
    source = source_path.read_text(encoding="utf-8").splitlines()
    vrefs = vref_path.read_text(encoding="utf-8").splitlines()
    indices = [int(value) for value in plan["frozen_panel"]["target_indices"]]
    expected_vrefs = plan["frozen_panel"]["verse_references"]
    if [vrefs[index] for index in indices] != expected_vrefs:
        raise ValueError("Frozen verse references changed")
    by_language: dict[str, list[dict]] = {}
    for language in plan["language_panel"]:
        code = language["code"]
        target_path = resolve_path(plan["corpus"]["target_files"][code])
        target = target_path.read_text(encoding="utf-8").splitlines()
        if not (len(source) == len(vrefs) == len(target)):
            raise ValueError(f"Parallel line counts differ for {code}")
        tasks = []
        for slot, index in enumerate(indices, 1):
            reference = target[index].strip()
            if not reference or reference.startswith("<"):
                raise ValueError(f"Missing frozen reference for {code} index {index}")
            tasks.append(
                {
                    "task_id": f"{code}|line-{index + 1:05d}",
                    "language_code": code,
                    "language_name": language["name"],
                    "target_index": index,
                    "line_number": index + 1,
                    "verse_reference": vrefs[index],
                    "verse_slot": slot,
                    "source_text": source[index].strip(),
                    "reference_text": reference,
                    "static_messages": [],
                }
            )
        by_language[code] = tasks
    return by_language


def build_raw_trials(plan: dict | None = None) -> list[TrialSpec]:
    plan = plan or load_plan()
    tasks_by_language = frozen_tasks(plan)
    source_path = resolve_path(plan["corpus"]["source_file"])
    vref_path = resolve_path(plan["corpus"]["verse_reference_file"])
    source = source_path.read_text(encoding="utf-8").splitlines()
    vrefs = vref_path.read_text(encoding="utf-8").splitlines()
    trials = []
    for language in plan["language_panel"]:
        code = language["code"]
        tasks = tasks_by_language[code]
        target_path = resolve_path(plan["corpus"]["target_files"][code])
        target = target_path.read_text(encoding="utf-8").splitlines()
        masked = mask_target_lines(target, tasks)
        masked, duplicate_indices = mask_reference_duplicates(
            masked,
            [task["reference_text"] for task in tasks],
        )
        corpus = CorpusPair(source_path, target_path, source, masked, vrefs)
        retriever = BranchingBM25(corpus, coverage_weight=0.5, max_restarts=10)
        for task in tasks:
            examples = retriever.search_by_index(task["target_index"], 10)
            if len(examples) != 10 or any(example.target.startswith("<") for example in examples):
                raise ValueError(f"Invalid evidence for {task['task_id']}")
            messages = raw_messages(language["name"], examples, task["source_text"])
            visible = "\n".join(message.content for message in messages)
            if task["reference_text"] in visible:
                raise ValueError(f"Held-out reference leaked for {task['task_id']}")
            task["static_messages"] = [
                {"role": message.role, "content": message.content}
                for message in messages
            ]
            trials.append(
                TrialSpec(
                    trial_id=f"{RAW_ARM}|{task['task_id']}",
                    unit_id=task["task_id"],
                    arm=RAW_ARM,
                    model=plan["execution"]["raw_model"],
                    messages=messages,
                    source_text=task["source_text"],
                    reference_text=task["reference_text"],
                    line_number=task["line_number"],
                    output_tag="translation",
                    require_output_tag=True,
                    temperature=None,
                    max_tokens=512,
                    reasoning_effort="none",
                    metadata={
                        "language_code": code,
                        "language_name": language["name"],
                        "target_script": language["script"],
                        "resource_tier": language["resource_tier"],
                        "family": language["family"],
                        "verse_reference": task["verse_reference"],
                        "verse_slot": task["verse_slot"],
                        "target_index": task["target_index"],
                        "retrieved_example_count": 10,
                        "retrieval_strategy": "full-corpus branching-BM25",
                        "example_indices": [example.index for example in examples],
                        "duplicate_reference_indices_masked": [
                            index + 1 for index in duplicate_indices
                        ],
                    },
                )
            )
    expected = int(plan["execution"]["raw_calls"])
    if len(trials) != expected:
        raise ValueError(f"Expected {expected} raw calls; got {len(trials)}")
    return trials


def tasks_with_prompts(plan: dict | None = None) -> dict[str, list[dict]]:
    plan = plan or load_plan()
    tasks = frozen_tasks(plan)
    prompts = {trial.unit_id: trial for trial in build_raw_trials(plan)}
    for language_tasks in tasks.values():
        for task in language_tasks:
            trial = prompts[task["task_id"]]
            task["static_messages"] = [
                {"role": message.role, "content": message.content}
                for message in trial.messages
            ]
    return tasks


@lru_cache(maxsize=1)
def cached_tasks_with_prompts() -> dict[str, list[dict]]:
    return tasks_with_prompts(load_plan())


def build_project(
    root: Path,
    arm: str,
    code: str,
    *,
    plan: dict,
    preload_baseline: bool = False,
) -> dict:
    if arm not in {AGENT_ARM, TERRA_AGENT_ARM}:
        raise ValueError(f"Unknown agent arm: {arm}")
    tasks = cached_tasks_with_prompts()
    # This benchmark process uses one immutable task panel. Leaving the module
    # hook installed avoids a restore race when projects are built in parallel.
    base_project.frozen_tasks = lambda unused_plan=None: tasks
    manifest = base_project.build_project(root, "codex_project", code, plan=plan)
    (root / "EXPLORATION_PROTOCOL.md").write_text(
        PROTOCOL.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    task_path = root / "TASK.md"
    preloaded_note = (
        "\nThe exact ordered top-ten baseline examples for every task were "
        "provided directly in your launch prompt. Re-running the required "
        "BM25 commands verifies that baseline; it does not count as going "
        "beyond it. Use the remaining exploration steps to seek additional "
        "evidence that can improve the translations.\n"
        if preload_baseline
        else ""
    )
    task_path.write_text(
        task_path.read_text(encoding="utf-8")
        + preloaded_note
        + "\nYou must complete every step in `EXPLORATION_PROTOCOL.md` and write "
        + "the required `.runner/evidence.json` before returning translations.\n",
        encoding="utf-8",
    )
    references = {task["task_id"]: task["reference_text"] for task in tasks[code]}
    leaks = find_reference_leaks(root, references)
    if leaks:
        raise ValueError(f"Held-out reference leaked into agent project: {leaks}")
    manifest["base_project_arm"] = manifest["arm"]
    manifest["arm"] = arm
    manifest["instruction_protocol_sha256"] = sha256_file(PROTOCOL)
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
            if not isinstance(row.get("passage_or_parallel_lines"), list) or not row["passage_or_parallel_lines"]:
                raise ValueError("missing passage or parallel evidence")
            if not isinstance(row.get("concordance_queries"), list) or not row["concordance_queries"]:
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
