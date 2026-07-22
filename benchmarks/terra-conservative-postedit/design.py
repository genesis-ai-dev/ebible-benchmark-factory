"""Frozen design helpers for conservative Terra post-editing."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import yaml

from ebiblebench.agent_harness import (
    find_reference_leaks,
    project_file_manifest,
    write_json,
)
from ebiblebench.models import Message, TrialSpec


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
BASE_BENCHMARK = HERE.parent / "luna-prompt-vs-agent-confirmation"
HARNESS = HERE.parent / "agentic-translation-harness"
sys.path.insert(0, str(BASE_BENCHMARK))
sys.path.insert(0, str(HARNESS))

import study as base_study


BASELINE_ARM = "prompted_terra"
REVIEW_ARM = "conservative_review_terra"
AGENT_ARM = "conservative_agent_terra"
FORCED_REVIEW_ARM = "forced_review_terra"
FORCED_AGENT_ARM = "forced_agent_terra"
POSTEDIT_SYSTEM = """You are a conservative Bible-translation post-editor working in {language}.
The supplied baseline draft is presumptively correct. Repair it only when the English source and approved target-language examples support a concrete semantic, grammatical, orthographic, or corpus-consistency defect. Do not replace attested wording merely for stylistic variety. If no supported defect exists, return the baseline draft byte-for-byte. Do not explain your answer. Return exactly one translation wrapped in <translation> and </translation>."""
FORCED_SYSTEM = """You are an exacting Bible-translation post-editor working in {language}.
The supplied baseline draft is guaranteed not to be perfect. You must improve it and your final translation must differ from the draft. Preserve correct material, identify at least one concrete semantic, grammatical, orthographic, or corpus-consistency weakness, and make the smallest correction supported by the English source and approved target-language examples. Do not make an arbitrary synonym substitution merely to be different. Do not explain your answer. Return exactly one improved translation wrapped in <translation> and </translation>."""


def load_design() -> dict:
    return yaml.safe_load((HERE / "plan.yaml").read_text(encoding="utf-8"))


def base_plan() -> dict:
    plan = base_study.load_plan()
    return {
        **plan,
        "execution": {
            **plan["execution"],
            "raw_model": "openai/gpt-5.6-terra",
            "agent_model": "gpt-5.6-terra",
            "model": "gpt-5.6-terra",
            "reasoning_effort": "none",
        },
    }


def baseline_path() -> Path:
    path = (HERE / load_design()["baseline"]["run"] / "trials.jsonl").resolve()
    expected = load_design()["baseline"]["trials_sha256"]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Frozen baseline changed: {actual} != {expected}")
    return path


@lru_cache(maxsize=1)
def baseline_rows() -> list[dict]:
    rows = [
        json.loads(line)
        for line in baseline_path().read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(rows) != 36 or {row["arm"] for row in rows} != {BASELINE_ARM}:
        raise ValueError("Expected 36 frozen prompted-Terra rows")
    if any(row.get("completion", {}).get("error") for row in rows):
        raise ValueError("Frozen baseline contains failed calls")
    return rows


@lru_cache(maxsize=1)
def tasks_with_drafts() -> dict[str, list[dict]]:
    tasks = copy.deepcopy(base_study.cached_tasks_with_prompts())
    drafts = {row["unit_id"]: row for row in baseline_rows()}
    for language_tasks in tasks.values():
        for task in language_tasks:
            row = drafts[task["task_id"]]
            if task["source_text"] != row["source_text"]:
                raise ValueError(f"Source mismatch: {task['task_id']}")
            if task["reference_text"] != row["reference_text"]:
                raise ValueError(f"Reference mismatch: {task['task_id']}")
            task["baseline_draft"] = row["translated_text"]
            task["baseline_chrf"] = row["metrics"]["chrf"]
            task["baseline_trial_id"] = row["trial_id"]
    return tasks


def review_user_prompt(row: dict) -> str:
    original = row["messages"][1]["content"]
    return (
        original
        + "\n\nBaseline draft to conservatively post-edit:\n"
        + row["translated_text"]
        + "\n\nSilently audit every source proposition and the draft's grammar, script, "
        "and consistency with the approved examples. Preserve the draft exactly "
        "unless those materials support a concrete correction. Do not make a "
        "change merely to use a synonym or different style. Return only the kept "
        "or minimally corrected translation in the required tags."
    )


def review_trials() -> list[TrialSpec]:
    trials = []
    for row in baseline_rows():
        language = row["metadata"]["language_name"]
        messages = (
            Message("system", POSTEDIT_SYSTEM.format(language=language)),
            Message("user", review_user_prompt(row)),
        )
        visible = "\n".join(message.content for message in messages)
        if row["reference_text"] in visible:
            raise ValueError(f"Held-out reference leaked: {row['unit_id']}")
        trials.append(
            TrialSpec(
                trial_id=f"{REVIEW_ARM}|{row['unit_id']}",
                unit_id=row["unit_id"],
                arm=REVIEW_ARM,
                model="openai/gpt-5.6-terra",
                messages=messages,
                source_text=row["source_text"],
                reference_text=row["reference_text"],
                line_number=row["line_number"],
                output_tag="translation",
                require_output_tag=True,
                temperature=None,
                max_tokens=512,
                reasoning_effort="none",
                metadata={
                    **row["metadata"],
                    "baseline_trial_id": row["trial_id"],
                    "baseline_draft": row["translated_text"],
                    "baseline_chrf": row["metrics"]["chrf"],
                },
            )
        )
    return trials


def forced_review_user_prompt(row: dict) -> str:
    return (
        row["messages"][1]["content"]
        + "\n\nBaseline draft that is guaranteed to contain at least one improvable defect:\n"
        + row["translated_text"]
        + "\n\nYou are not allowed to return this draft unchanged. Silently find its "
        "weakest source-faithfulness, grammar, orthography, or corpus-consistency "
        "point and repair it. Preserve everything else. The result must be "
        "meaningfully improved and byte-different, not arbitrarily rephrased. "
        "Return only the improved translation in the required tags."
    )


def forced_review_trials() -> list[TrialSpec]:
    trials = []
    for row in baseline_rows():
        language = row["metadata"]["language_name"]
        messages = (
            Message("system", FORCED_SYSTEM.format(language=language)),
            Message("user", forced_review_user_prompt(row)),
        )
        visible = "\n".join(message.content for message in messages)
        if row["reference_text"] in visible:
            raise ValueError(f"Held-out reference leaked: {row['unit_id']}")
        trials.append(
            TrialSpec(
                trial_id=f"{FORCED_REVIEW_ARM}|{row['unit_id']}",
                unit_id=row["unit_id"],
                arm=FORCED_REVIEW_ARM,
                model="openai/gpt-5.6-terra",
                messages=messages,
                source_text=row["source_text"],
                reference_text=row["reference_text"],
                line_number=row["line_number"],
                output_tag="translation",
                require_output_tag=True,
                temperature=None,
                max_tokens=512,
                reasoning_effort="none",
                metadata={
                    **row["metadata"],
                    "baseline_trial_id": row["trial_id"],
                    "baseline_draft": row["translated_text"],
                    "baseline_chrf": row["metrics"]["chrf"],
                    "mandatory_revision": True,
                },
            )
        )
    return trials


def evidence_block(task: dict) -> str:
    return (
        f"## {task['verse_reference']} (line {task['line_number']})\n\n"
        f"Source:\n{task['source_text']}\n\n"
        f"Baseline draft (preserve unless a concrete defect is proven):\n"
        f"{task['baseline_draft']}\n\n"
        "Exact baseline prompt and approved top-ten evidence:\n\n"
        f"{task['static_messages'][1]['content']}"
    )


def agent_initial_prompt(language: str, tasks: list[dict]) -> str:
    commands = "\n".join(
        f"python3 tools/search_examples.py --line-number {task['line_number']} --top-k 10"
        for task in tasks
    )
    blocks = "\n\n".join(evidence_block(task) for task in tasks)
    return f"""You are conservatively post-editing three existing {language} Bible translations.

The drafts below are presumptively correct. Your job is defect detection, not fresh translation or stylistic rewriting. Change a draft only for a concrete semantic, grammatical, orthographic, or corpus-consistency defect supported by the English source and target-corpus evidence. If no such defect exists, keep it byte-for-byte.

This first turn is research only. Read AGENTS.md, TASK.md, EXPLORATION_PROTOCOL.md, and POSTEDIT_PROTOCOL.md. Run all three baseline searches, then investigate immediate context and target concordances only where they test a specific uncertainty:

```bash
{commands}
```

For every task, write a keep/revise decision to `.runner/postedit_evidence.json` exactly as POSTEDIT_PROTOCOL.md requires. Do not return translations in this turn. Reply only that the post-edit research phase is complete.

{blocks}
"""


def agent_continuation_prompt(language: str, tasks: list[dict]) -> str:
    concise = "\n\n".join(evidence_block(task) for task in tasks)
    return f"""The conservative research gate is complete. Now post-edit the three {language} drafts.

Read `.runner/postedit_evidence.json`. A `keep` decision requires the baseline draft byte-for-byte. For `revise`, make only changes needed to repair the recorded defects and supported by the cited corpus evidence. Do not introduce stylistic synonyms or unrelated improvements. Return only the required structured translation JSON.

For recency, the exact sources, baseline drafts, and top-ten evidence are repeated below:

{concise}
"""


def forced_evidence_block(task: dict) -> str:
    return (
        f"## {task['verse_reference']} (line {task['line_number']})\n\n"
        f"Source:\n{task['source_text']}\n\n"
        f"Imperfect baseline draft (must be improved):\n{task['baseline_draft']}\n\n"
        "Exact baseline prompt and approved top-ten evidence:\n\n"
        f"{task['static_messages'][1]['content']}"
    )


def forced_agent_initial_prompt(language: str, tasks: list[dict]) -> str:
    commands = "\n".join(
        f"python3 tools/search_examples.py --line-number {task['line_number']} --top-k 10"
        for task in tasks
    )
    blocks = "\n\n".join(forced_evidence_block(task) for task in tasks)
    return f"""You are improving three existing {language} Bible translations.

Every supplied draft is guaranteed not to be perfect. You must improve every draft, and each final string must differ from its baseline. Preserve correct material and find the smallest concrete semantic, grammatical, orthographic, or corpus-consistency repair supported by the English and target corpus. Do not use arbitrary stylistic novelty merely to differ.

This first turn is research only. Read AGENTS.md, TASK.md, EXPLORATION_PROTOCOL.md, and FORCED_POSTEDIT_PROTOCOL.md. Run all three baseline searches, then investigate the weakest span in each draft using passage context and target concordances:

```bash
{commands}
```

For every task, write `decision: "revise"`, a specific defect, and supporting corpus lines to `.runner/postedit_evidence.json`. Do not return translations in this turn. Reply only that the mandatory-revision research phase is complete.

{blocks}
"""


def forced_agent_continuation_prompt(language: str, tasks: list[dict]) -> str:
    blocks = "\n\n".join(forced_evidence_block(task) for task in tasks)
    return f"""The mandatory-revision evidence gate is complete. Now improve all three {language} drafts.

Read `.runner/postedit_evidence.json`. Every output must differ from its baseline and repair the recorded defect. Preserve all unrelated correct material; make the smallest evidence-backed improvement rather than an arbitrary synonym change. Return only the required structured translation JSON.

For recency, the exact sources, imperfect drafts, and top-ten evidence are repeated below:

{blocks}
"""


def build_agent_project(root: Path, arm: str, code: str, *, plan: dict) -> dict:
    if arm not in {AGENT_ARM, FORCED_AGENT_ARM}:
        raise ValueError(f"Unknown arm: {arm}")
    base_study.base_project.frozen_tasks = lambda unused_plan=None: tasks_with_drafts()
    manifest = base_study.build_project(
        root,
        base_study.TERRA_AGENT_ARM,
        code,
        plan=plan,
        preload_baseline=True,
    )
    protocol_name = (
        "FORCED_POSTEDIT_PROTOCOL.md" if arm == FORCED_AGENT_ARM else "POSTEDIT_PROTOCOL.md"
    )
    (root / protocol_name).write_text(
        (HERE / protocol_name).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    task_path = root / "TASK.md"
    task_path.write_text(
        task_path.read_text(encoding="utf-8")
        + "\nThis is draft post-editing, not fresh translation. Complete "
        + protocol_name
        + " and write `.runner/postedit_evidence.json`.\n",
        encoding="utf-8",
    )
    references = {
        task["task_id"]: task["reference_text"]
        for task in tasks_with_drafts()[code]
    }
    leaks = find_reference_leaks(root, references)
    if leaks:
        raise ValueError(f"Held-out reference leaked: {leaks}")
    manifest["base_project_arm"] = manifest["arm"]
    manifest["arm"] = arm
    manifest["reference_leaks"] = leaks
    manifest["files"] = project_file_manifest(
        root,
        ignored_parts=base_study.base_project.MANIFEST_IGNORES,
    )
    write_json(root / "project_manifest.json", manifest)
    return manifest


def prompt_signature() -> str:
    digest = hashlib.sha256()
    for trial in review_trials():
        digest.update(trial.trial_id.encode())
        for message in trial.messages:
            digest.update(message.role.encode())
            digest.update(message.content.encode())
    tasks = tasks_with_drafts()
    for code in sorted(tasks):
        digest.update(agent_initial_prompt(tasks[code][0]["language_name"], tasks[code]).encode())
        digest.update(agent_continuation_prompt(tasks[code][0]["language_name"], tasks[code]).encode())
    return digest.hexdigest()


def forced_prompt_signature() -> str:
    digest = hashlib.sha256()
    for trial in forced_review_trials():
        digest.update(trial.trial_id.encode())
        for message in trial.messages:
            digest.update(message.role.encode())
            digest.update(message.content.encode())
    tasks = tasks_with_drafts()
    for code in sorted(tasks):
        language = tasks[code][0]["language_name"]
        digest.update(forced_agent_initial_prompt(language, tasks[code]).encode())
        digest.update(forced_agent_continuation_prompt(language, tasks[code]).encode())
    return digest.hexdigest()
