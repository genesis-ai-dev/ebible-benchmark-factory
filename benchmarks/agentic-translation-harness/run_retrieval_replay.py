#!/usr/bin/env python3
"""Replay the project retriever's ten examples through raw Luna."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from dotenv import load_dotenv

from ebiblebench.agent_harness import mask_reference_duplicates, mask_target_lines
from ebiblebench.corpus import CorpusPair
from ebiblebench.models import Message, TrialSpec
from ebiblebench.providers import OpenRouterProvider
from ebiblebench.retrieval import BranchingBM25
from ebiblebench.runner import BenchmarkRunner
from ebiblebench.storage import RunStore

from project import PROJECT_ROOT, frozen_tasks, load_plan, resolve_configured_path


MODEL = "openai/gpt-5.6-luna"


def _messages(system: str, examples: list, source: str) -> tuple[Message, Message]:
    sections = ["Relevant approved translation examples:"]
    for number, example in enumerate(examples, 1):
        sections.append(
            f"Example {number}:\nSource: {example.source}\n"
            f"Translation: {example.target}"
        )
    sections.append(f"Translate this next source verse:\n{source}")
    return Message("system", system), Message("user", "\n\n".join(sections))


def build_trials(plan: dict) -> list[TrialSpec]:
    tasks_by_language = frozen_tasks(plan)
    source = resolve_configured_path(plan["corpus"]["source_file"])
    vrefs = resolve_configured_path(plan["corpus"]["verse_reference_file"])
    source_lines = source.read_text(encoding="utf-8").splitlines()
    verse_references = vrefs.read_text(encoding="utf-8").splitlines()
    trials = []
    for language in plan["language_panel"]:
        code = language["code"]
        tasks = tasks_by_language[code]
        target = resolve_configured_path(plan["corpus"]["target_files"][code])
        target_lines = target.read_text(encoding="utf-8").splitlines()
        masked = mask_target_lines(target_lines, tasks)
        masked, duplicate_indices = mask_reference_duplicates(
            masked, [task["reference_text"] for task in tasks]
        )
        corpus = CorpusPair(
            source,
            target,
            source_lines,
            masked,
            verse_references,
        )
        retriever = BranchingBM25(corpus, coverage_weight=0.5, max_restarts=10)
        for task in tasks:
            examples = retriever.search_by_index(task["target_index"], 10)
            if len(examples) != 10 or any(
                example.target.startswith("<") for example in examples
            ):
                raise ValueError(f"Invalid replay evidence for {task['task_id']}")
            original_system = task["static_messages"][0]["content"]
            messages = _messages(original_system, examples, task["source_text"])
            visible_prompt = "\n".join(message.content for message in messages)
            if task["reference_text"] in visible_prompt:
                raise ValueError(f"Held-out reference leaked for {task['task_id']}")
            replay_indices = [example.index for example in examples]
            trials.append(
                TrialSpec(
                    trial_id=f"retrieval_replay|{task['task_id']}",
                    unit_id=task["task_id"],
                    arm="retrieval_replay",
                    model=MODEL,
                    messages=messages,
                    source_text=task["source_text"],
                    reference_text=task["reference_text"],
                    line_number=task["line_number"],
                    output_tag="translation",
                    require_output_tag=True,
                    temperature=None,
                    max_tokens=int(task["raw_luna"]["max_tokens"]),
                    reasoning_effort="none",
                    metadata={
                        "language_code": code,
                        "language_name": language["name"],
                        "target_script": language["script"],
                        "retrieved_example_count": 10,
                        "retrieval_strategy": "project branching-BM25 replay",
                        "example_indices": replay_indices,
                        "original_raw_example_indices": task["example_indices"],
                        "example_overlap": len(
                            set(replay_indices).intersection(task["example_indices"])
                        ),
                        "duplicate_reference_indices_masked": [
                            index + 1 for index in duplicate_indices
                        ],
                        "verse_reference": task["verse_reference"],
                    },
                )
            )
    if len(trials) != 24:
        raise ValueError(f"Expected 24 replay calls; got {len(trials)}")
    return trials


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    if not args.yes:
        raise SystemExit("Refusing paid replay calls without explicit --yes")
    if args.env_file:
        load_dotenv(args.env_file.expanduser().resolve(), override=False)
    plan = load_plan()
    trials = build_trials(plan)
    signature = hashlib.sha256(
        json.dumps(
            [trial.to_dict() for trial in trials],
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    manifest = {
        "analysis_type": "post-hoc retrieval replay control",
        "does_not_replace_primary": True,
        "plan": {
            "name": "agentic-translation-retrieval-replay",
            "question": (
                "Can raw Luna reproduce the project agent's gain when given the "
                "project retriever's exact ten examples?"
            ),
            "decision": "Separate evidence retrieval from agent-harness value.",
            "primary_metric": "chrf",
            "execution": {
                "model": MODEL,
                "reasoning_effort": "none",
                "workers": args.workers,
                "trial_count": 24,
            },
        },
        "trial_signature": signature,
        "source_primary_run_id": "20260722T152140Z-codex-luna-agentic",
        "evidence": (
            "Deterministic top-10 BranchingBM25 output from each masked project; "
            "no project files, shell tools, or persistent agent session."
        ),
    }
    result_root = (
        PROJECT_ROOT
        / "benchmark_results"
        / "agentic-translation-harness"
        / "retrieval-replay"
    )
    store = RunStore.create(
        result_root,
        "agentic-translation-retrieval-replay",
        signature,
        manifest,
    )
    provider = OpenRouterProvider(
        provider_sort="throughput",
        reasoning_effort="none",
    )
    runner = BenchmarkRunner(provider, store, workers=args.workers, retries=4)
    rows = runner.run(trials, seed=20260722)
    summary = {
        "status": "complete",
        "calls": len(rows),
        "failures": sum(bool(row["completion"]["error"]) for row in rows),
        "reported_cost_usd": sum(
            row["completion"]["cost"] or 0 for row in rows
        ),
        "mean_example_overlap_with_original_ten": sum(
            row["metadata"]["example_overlap"] for row in rows
        )
        / len(rows),
    }
    report = (
        "# Retrieval replay execution\n\n"
        f"Completed {summary['calls']} raw Luna calls with "
        f"{summary['failures']} failures. Analysis against agent arms is produced "
        "by `analyze_replay.py`.\n"
    )
    store.finish(summary, report)
    print(store.run_dir)


if __name__ == "__main__":
    main()
