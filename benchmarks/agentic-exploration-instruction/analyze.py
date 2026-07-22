#!/usr/bin/env python3
"""Language-clustered analysis of the exploration-instruction A/B."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from ebiblebench.sampling import stable_seed


HERE = Path(__file__).resolve().parent
HARNESS = HERE.parent / "agentic-translation-harness"
sys.path.insert(0, str(HARNESS))

import project as base_project

from study import ARMS, execution_plan


BASE_SPEC = importlib.util.spec_from_file_location(
    "exploration_base_analysis", HARNESS / "analyze.py"
)
assert BASE_SPEC is not None and BASE_SPEC.loader is not None
BASE = importlib.util.module_from_spec(BASE_SPEC)
BASE_SPEC.loader.exec_module(BASE)


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def agent_rows(sessions: list[dict], plan: dict) -> list[dict]:
    scripts = {row["code"]: row["script"] for row in plan["language_panel"]}
    rows = []
    for session in sessions:
        for translation in session["translations"]:
            code = session["language_code"]
            rows.append(
                {
                    "trial_id": f"{session['arm']}|{translation['task_id']}",
                    "unit_id": translation["task_id"],
                    "arm": session["arm"],
                    "source_text": translation["source_text"],
                    "reference_text": translation["reference_text"],
                    "translated_text": translation["translated_text"],
                    "metrics": translation["metrics"],
                    "metadata": {
                        "language_code": code,
                        "target_script": scripts[code],
                        "retrieved_example_count": 10,
                    },
                    "completion": {
                        "error": session.get("failure", ""),
                        "prompt_tokens": session.get("trace_summary", {})
                        .get("usage", {})
                        .get("input_tokens", 0),
                        "completion_tokens": session.get("trace_summary", {})
                        .get("usage", {})
                        .get("output_tokens", 0),
                        "cost": None,
                    },
                }
            )
    return rows


def operational(sessions: list[dict], arm: str) -> dict:
    selected = [row for row in sessions if row["arm"] == arm]
    calls = [
        [
            call
            for call in row.get("trace_summary", {}).get("tool_calls", [])
            if call.get("event") in {None, "item.completed"}
        ]
        for row in selected
    ]
    return {
        "sessions": len(selected),
        "failed_sessions": sum(bool(row.get("failure")) for row in selected),
        "mean_elapsed_seconds": float(
            np.mean([row.get("elapsed_seconds", 0) for row in selected])
        ),
        "mean_completed_tool_calls": float(np.mean([len(value) for value in calls])),
        "mean_input_tokens": float(
            np.mean(
                [
                    row.get("trace_summary", {})
                    .get("usage", {})
                    .get("input_tokens", 0)
                    for row in selected
                ]
            )
        ),
        "evidence_compliance": float(
            np.mean(
                [
                    row.get("exploration_evidence", {}).get("valid", False)
                    for row in selected
                ]
            )
        ),
    }


def render_report(result: dict) -> str:
    primary = result["effects"]["deliberate_minus_standard"]
    successful = result["successful_session_sensitivity"]
    lines = [
        "# Explore-before-translating instruction result",
        "",
        "Every mean gives each language equal weight.",
        "",
        "| System | Macro chrF++ | Failures | Mean completed tools |",
        "|---|---:|---:|---:|",
    ]
    labels = {
        "standard_project": "Standard project agent",
        "deliberate_exploration": "Deliberate exploration agent",
        "retrieval_replay": "Raw Luna, full-corpus top ten",
    }
    for arm in labels:
        cell = result["cells"][arm]
        tools = result["operations"].get(arm, {}).get("mean_completed_tool_calls")
        lines.append(
            f"| {labels[arm]} | {cell['macro_mean_chrf']:.2f} | "
            f"{cell['failures']}/{cell['verses']} | "
            f"{'—' if tools is None else f'{tools:.1f}'} |"
        )
    lines.extend(
        [
            "",
            f"Primary deliberate minus standard effect: {primary['mean_difference']:+.2f} "
            f"`[{primary['ci_low']:+.2f}, {primary['ci_high']:+.2f}]`.",
            "",
            "The frozen rule requires at least +2 chrF++ and a positive lower bound.",
            "",
            f"Successful-session sensitivity (six languages): "
            f"{successful['mean_difference']:+.2f} "
            f"`[{successful['ci_low']:+.2f}, {successful['ci_high']:+.2f}]`. "
            "This excludes the two languages whose opposite arms suffered "
            "session-level infrastructure failures and is not the primary result.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    args = parser.parse_args()
    run = args.run.expanduser().resolve()
    sessions = load_jsonl(run / "sessions.jsonl")
    if len(sessions) != 16:
        raise ValueError("Full analysis requires 16 sessions")
    plan = execution_plan()
    rows = agent_rows(sessions, plan)
    replay_path = (
        HERE / plan["instruction_study"]["parent"]["retrieval_replay_run"]
    ).resolve()
    rows += load_jsonl(replay_path / "trials.jsonl")
    cells = {
        arm: BASE.PANEL.macro_cell(rows, arm, 10)
        for arm in (*ARMS, "retrieval_replay")
    }
    contrasts = {
        "deliberate_minus_standard": (
            "deliberate_exploration",
            "standard_project",
        ),
        "deliberate_minus_replay": (
            "deliberate_exploration",
            "retrieval_replay",
        ),
        "standard_minus_replay": ("standard_project", "retrieval_replay"),
    }
    effects = {
        key: BASE.PANEL.hierarchical_effect(
            rows,
            treatment,
            baseline,
            samples=args.bootstrap_samples,
            seed=stable_seed(20260722, "exploration", key),
            practical_margin=2.0,
        )
        for key, (treatment, baseline) in contrasts.items()
    }
    successful = BASE.PANEL.successful_pair_rows(
        rows,
        "deliberate_exploration",
        "standard_project",
    )
    successful_session_sensitivity = BASE.PANEL.hierarchical_effect(
        successful,
        "deliberate_exploration",
        "standard_project",
        samples=args.bootstrap_samples,
        seed=stable_seed(20260722, "exploration", "successful-session"),
        practical_margin=2.0,
    )
    primary = effects["deliberate_minus_standard"]
    result = {
        "status": "complete",
        "run_id": run.name,
        "question": plan["question"],
        "cells": cells,
        "effects": effects,
        "successful_session_sensitivity": successful_session_sensitivity,
        "primary_rule_passed": primary["mean_difference"] >= 2.0
        and primary["ci_low"] > 0,
        "operations": {arm: operational(sessions, arm) for arm in ARMS},
        "per_translation_rows": rows,
    }
    (run / "analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (run / "report.md").write_text(render_report(result), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
