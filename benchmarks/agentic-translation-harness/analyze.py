#!/usr/bin/env python3
"""Compare the agent arms with frozen raw-model outputs."""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.sampling import stable_seed

from project import BENCHMARK, frozen_tasks, load_jsonl, load_plan


PANEL_ANALYSIS_PATH = BENCHMARK.parent / "low-resource-panel" / "analyze.py"
SPEC = importlib.util.spec_from_file_location("agentic_panel_analysis", PANEL_ANALYSIS_PATH)
assert SPEC is not None and SPEC.loader is not None
PANEL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PANEL)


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
                        "prompt_tokens": session.get("trace_summary", {}).get("usage", {}).get("input_tokens", 0),
                        "completion_tokens": session.get("trace_summary", {}).get("usage", {}).get("output_tokens", 0),
                        "cost": None,
                    },
                }
            )
    return rows


def comparator_rows(plan: dict) -> list[dict]:
    frozen = plan["frozen_panel"]
    original = load_jsonl((BENCHMARK / frozen["original_trials_file"]).resolve())
    luna = load_jsonl((BENCHMARK / frozen["luna_trials_file"]).resolve())
    selected = []
    for row in original + luna:
        if row["arm"] not in {"fable", "sonnet", "luna56"}:
            continue
        if int(row["metadata"]["retrieved_example_count"]) != 10:
            continue
        code = row["metadata"]["language_code"]
        selected.append(
            {
                **row,
                "unit_id": f"{code}|line-{int(row['line_number']):05d}",
            }
        )
    return selected


def operational_summary(sessions: list[dict], arm: str) -> dict:
    selected = [row for row in sessions if row["arm"] == arm]
    completed_calls = [
        [
            call
            for call in row.get("trace_summary", {}).get("tool_calls", [])
            if call.get("event") in {None, "item.completed"}
        ]
        for row in selected
    ]
    tool_counts = [len(calls) for calls in completed_calls]
    searches = [
        sum(
            str(call.get("command") or "").count("search_examples.py")
            for call in calls
        )
        for calls in completed_calls
    ]
    elapsed = [float(row.get("elapsed_seconds", 0)) for row in selected]
    input_tokens = [
        int(row.get("trace_summary", {}).get("usage", {}).get("input_tokens", 0) or 0)
        for row in selected
    ]
    output_tokens = [
        int(row.get("trace_summary", {}).get("usage", {}).get("output_tokens", 0) or 0)
        for row in selected
    ]
    return {
        "sessions": len(selected),
        "failed_sessions": sum(bool(row.get("failure")) for row in selected),
        "mean_elapsed_seconds": float(np.mean(elapsed)),
        "total_elapsed_seconds": float(sum(elapsed)),
        "mean_tool_calls": float(np.mean(tool_counts)),
        "total_tool_calls": int(sum(tool_counts)),
        "total_search_invocations": int(sum(searches)),
        "total_input_tokens": int(sum(input_tokens)),
        "total_output_tokens": int(sum(output_tokens)),
    }


def render_report(result: dict) -> str:
    cells = result["cells"]
    effects = result["effects"]
    lines = [
        "# Agentic translation harness result",
        "",
        "Every macro mean gives each language equal weight.",
        "",
        "| System | Mean chrF++ | Failures |",
        "|---|---:|---:|",
    ]
    labels = {
        "codex_project": "Codex Luna — searchable project",
        "codex_static": "Codex Luna — static ten-example batch",
        "luna56": "Raw Luna — ten examples",
        "fable": "Raw Fable — ten examples",
        "sonnet": "Raw Sonnet — ten examples",
    }
    for key in ("codex_project", "codex_static", "luna56", "fable", "sonnet"):
        cell = cells[key]
        lines.append(
            f"| {labels[key]} | {cell['macro_mean_chrf']:.2f} | "
            f"{cell['failures']}/{cell['verses']} |"
        )
    lines.extend(["", "| Contrast | Effect (95% CI) |", "|---|---:|"])
    for key, label in (
        ("project_minus_static", "Project − static"),
        ("static_minus_raw_luna", "Static − raw Luna"),
        ("project_minus_raw_luna", "Project − raw Luna"),
        ("project_minus_fable", "Project − Fable"),
        ("project_minus_sonnet", "Project − Sonnet"),
    ):
        effect = effects[key]
        lines.append(
            f"| {label} | {effect['mean_difference']:+.2f} "
            f"`[{effect['ci_low']:+.2f}, {effect['ci_high']:+.2f}]` |"
        )
    lines.extend(
        [
            "",
            "## Valid-session sensitivity (post-hoc)",
            "",
            (
                "This excludes a whole language-arm session when Codex returned an "
                "invalid or unrelated payload. It does not replace the primary "
                "intent-to-treat result."
            ),
            "",
            "| Contrast | Languages / verses | Effect (95% CI) |",
            "|---|---:|---:|",
        ]
    )
    for key, label in (
        ("project_minus_static", "Project − static"),
        ("static_minus_raw_luna", "Static − raw Luna"),
        ("project_minus_raw_luna", "Project − raw Luna"),
    ):
        effect = result["successful_session_sensitivity"][key]
        lines.append(
            f"| {label} | {effect['languages']} / {effect['paired_verses']} | "
            f"{effect['mean_difference']:+.2f} "
            f"`[{effect['ci_low']:+.2f}, {effect['ci_high']:+.2f}]` |"
        )
    lines.extend(
        [
            "",
            "The primary project-minus-static rule requires at least +2 chrF++ and "
            "a positive lower confidence bound.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    args = parser.parse_args()
    run = args.run.expanduser().resolve()
    plan = load_plan()
    sessions = load_jsonl(run / "sessions.jsonl")
    expected_sessions = int(plan["execution"]["sessions"])
    if len(sessions) != expected_sessions:
        raise ValueError(f"Full analysis requires {expected_sessions} sessions")
    rows = agent_rows(sessions, plan) + comparator_rows(plan)
    cells = {
        arm: PANEL.macro_cell(rows, arm, 10)
        for arm in ("codex_project", "codex_static", "luna56", "fable", "sonnet")
    }
    contrasts = {
        "project_minus_static": ("codex_project", "codex_static"),
        "static_minus_raw_luna": ("codex_static", "luna56"),
        "project_minus_raw_luna": ("codex_project", "luna56"),
        "project_minus_fable": ("codex_project", "fable"),
        "project_minus_sonnet": ("codex_project", "sonnet"),
    }
    effects = {
        key: PANEL.hierarchical_effect(
            rows,
            treatment,
            baseline,
            samples=args.bootstrap_samples,
            seed=stable_seed(20260722, key),
            practical_margin=2.0,
        )
        for key, (treatment, baseline) in contrasts.items()
    }
    sensitivity_contrasts = {
        key: value
        for key, value in contrasts.items()
        if key
        in {
            "project_minus_static",
            "static_minus_raw_luna",
            "project_minus_raw_luna",
        }
    }
    successful_session_sensitivity = {}
    for key, (treatment, baseline) in sensitivity_contrasts.items():
        successful = PANEL.successful_pair_rows(rows, treatment, baseline)
        successful_session_sensitivity[key] = PANEL.hierarchical_effect(
            successful,
            treatment,
            baseline,
            samples=args.bootstrap_samples,
            seed=stable_seed(20260722, "successful-session", key),
            practical_margin=2.0,
        )
    primary = effects["project_minus_static"]
    result = {
        "status": "complete",
        "run_id": run.name,
        "question": plan["question"],
        "cells": cells,
        "effects": effects,
        "successful_session_sensitivity": successful_session_sensitivity,
        "primary_rule_passed": primary["mean_difference"] >= 2.0 and primary["ci_low"] > 0,
        "operations": {
            arm: operational_summary(sessions, arm) for arm in ("codex_static", "codex_project")
        },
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
