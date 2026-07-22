#!/usr/bin/env python3
"""Language-clustered analysis of prompted Luna versus the Luna agent."""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.sampling import stable_seed

from study import AGENT_ARM, RAW_ARM, HERE, load_plan


PANEL_PATH = HERE.parent / "low-resource-panel" / "analyze.py"
SPEC = importlib.util.spec_from_file_location("confirmation_panel_analysis", PANEL_PATH)
assert SPEC is not None and SPEC.loader is not None
PANEL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PANEL)


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def agent_rows(sessions: list[dict], plan: dict, agent_arm: str) -> list[dict]:
    metadata = {row["code"]: row for row in plan["language_panel"]}
    rows = []
    for session in sessions:
        code = session["language_code"]
        language = metadata[code]
        usage = session.get("trace_summary", {}).get("usage", {})
        for translation in session["translations"]:
            slot = plan["frozen_panel"]["line_numbers"].index(
                int(translation["line_number"])
            ) + 1
            rows.append(
                {
                    "trial_id": f"{agent_arm}|{translation['task_id']}",
                    "unit_id": translation["task_id"],
                    "arm": agent_arm,
                    "source_text": translation["source_text"],
                    "reference_text": translation["reference_text"],
                    "translated_text": translation["translated_text"],
                    "metrics": translation["metrics"],
                    "metadata": {
                        "language_code": code,
                        "language_name": language["name"],
                        "target_script": language["script"],
                        "resource_tier": language["resource_tier"],
                        "family": language["family"],
                        "verse_slot": slot,
                        "verse_reference": translation["verse_reference"],
                        "retrieved_example_count": 10,
                    },
                    "completion": {
                        "error": session.get("failure", ""),
                        "prompt_tokens": usage.get("input_tokens", 0),
                        "completion_tokens": usage.get("output_tokens", 0),
                        "cost": None,
                    },
                }
            )
    return rows


def operational(sessions: list[dict], required_lines: list[int]) -> dict:
    completed_calls = [
        [
            call
            for call in row.get("trace_summary", {}).get("tool_calls", [])
            if call.get("event") in {None, "item.completed"}
        ]
        for row in sessions
    ]
    return {
        "sessions": len(sessions),
        "failed_sessions": sum(bool(row.get("failure")) for row in sessions),
        "retried_sessions": sum(
            int(row.get("attempts_executed", 1)) > 1 for row in sessions
        ),
        "mean_elapsed_seconds": float(
            np.mean([float(row.get("elapsed_seconds", 0)) for row in sessions])
        ),
        "mean_completed_tool_calls": float(
            np.mean([len(calls) for calls in completed_calls])
        ),
        "mean_search_invocations": float(
            np.mean([int(row.get("search_invocations", 0)) for row in sessions])
        ),
        "mean_required_search_line_coverage": float(
            np.mean(
                [
                    len(
                        {
                            line_number
                            for line_number in required_lines
                            if any(
                                "search_examples.py" in str(call.get("command") or "")
                                and str(line_number) in str(call.get("command") or "")
                                for call in row.get("trace_summary", {}).get("tool_calls", [])
                            )
                        }
                    )
                    for row in sessions
                ]
            )
        ),
        "mean_input_tokens": float(
            np.mean(
                [
                    int(
                        row.get("trace_summary", {})
                        .get("usage", {})
                        .get("input_tokens", 0)
                        or 0
                    )
                    for row in sessions
                ]
            )
        ),
        "evidence_compliance": float(
            np.mean(
                [
                    bool(row.get("exploration_evidence", {}).get("valid"))
                    for row in sessions
                ]
            )
        ),
    }


def tier_descriptives(rows: list[dict], tier: str, arm: str) -> dict:
    selected = [
        row
        for row in rows
        if row["arm"] == arm and row["metadata"]["resource_tier"] == tier
    ]
    by_language: dict[str, list[dict]] = defaultdict(list)
    for row in selected:
        by_language[row["metadata"]["language_code"]].append(row)
    return {
        "languages": len(by_language),
        "verses": len(selected),
        "macro_mean_chrf": float(
            np.mean(
                [
                    np.mean([row["metrics"]["chrf"] for row in language_rows])
                    for language_rows in by_language.values()
                ]
            )
        ),
        "macro_mean_ter": float(
            np.mean(
                [
                    np.mean([row["metrics"]["ter"] for row in language_rows])
                    for language_rows in by_language.values()
                ]
            )
        ),
    }


def render_report(result: dict) -> str:
    effect = result["primary_effect"]
    lines = [
        (
            f"# Prompted {result['model_label']} versus preloaded staged "
            f"{result['model_label']} agent"
            if result.get("staged_research")
            else f"# Prompted {result['model_label']} versus explore-first "
            f"{result['model_label']} agent"
        ),
        "",
        "Every overall mean gives each language equal weight.",
        "",
        "| System | Macro chrF++ | Failures |",
        "|---|---:|---:|",
    ]
    for arm, label in (
        (result["raw_arm"], result["raw_label"]),
        (result["agent_arm"], result["agent_label"]),
    ):
        cell = result["cells"][arm]
        lines.append(
            f"| {label} | {cell['macro_mean_chrf']:.2f} | "
            f"{cell['failures']}/{cell['verses']} |"
        )
    lines.extend(
        [
            "",
            f"Primary agent-minus-prompted effect: {effect['mean_difference']:+.2f} "
            f"`[{effect['ci_low']:+.2f}, {effect['ci_high']:+.2f}]`; "
            f"{result['language_wins']['agent']}/{effect['languages']} language means favored the agent.",
            "",
            "| Written-resource tier | Languages | Prompted | Agent | Agent − prompted (95% CI) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for tier in ("sparse", "moderate", "broad"):
        raw = result["tiers"][tier][result["raw_arm"]]
        agent = result["tiers"][tier][result["agent_arm"]]
        tier_effect = result["tier_effects"][tier]
        lines.append(
            f"| {tier.title()} | {raw['languages']} | {raw['macro_mean_chrf']:.2f} | "
            f"{agent['macro_mean_chrf']:.2f} | {tier_effect['mean_difference']:+.2f} "
            f"`[{tier_effect['ci_low']:+.2f}, {tier_effect['ci_high']:+.2f}]` |"
        )
    lines.extend(
        [
            "",
            "The frozen confirmation rule requires at least +2 chrF++ and a positive 95% lower bound.",
            "Moderate and broad tier intervals are descriptive because each contains only two languages.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_run", type=Path)
    parser.add_argument("agent_run", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=30_000)
    args = parser.parse_args()
    raw_run = args.raw_run.expanduser().resolve()
    agent_run = args.agent_run.expanduser().resolve()
    plan = load_plan()
    raw = load_jsonl(raw_run / "trials.jsonl")
    sessions = load_jsonl(agent_run / "sessions.jsonl")
    raw_arms = {row["arm"] for row in raw}
    agent_arms = {row["arm"] for row in sessions}
    if len(raw_arms) != 1 or len(agent_arms) != 1:
        raise ValueError("Each run must contain exactly one arm")
    raw_arm = next(iter(raw_arms))
    agent_arm = next(iter(agent_arms))
    agent_manifest = json.loads(
        (agent_run / "manifest.json").read_text(encoding="utf-8")
    )
    staged = bool(agent_manifest.get("staged_research"))
    if len(raw) != 36 or len(sessions) != 12:
        raise ValueError("Full analysis requires 36 raw trials and 12 agent sessions")
    rows = raw + agent_rows(sessions, plan, agent_arm)
    cells = {
        arm: PANEL.macro_cell(rows, arm, 10) for arm in (raw_arm, agent_arm)
    }
    primary = PANEL.hierarchical_effect(
        rows,
        agent_arm,
        raw_arm,
        samples=args.bootstrap_samples,
        seed=stable_seed(20260723, "prompt-vs-agent-confirmation"),
        practical_margin=2.0,
    )
    tiers = {
        tier: {
            arm: tier_descriptives(rows, tier, arm)
            for arm in (raw_arm, agent_arm)
        }
        for tier in ("sparse", "moderate", "broad")
    }
    tier_effects = {}
    for tier in ("sparse", "moderate", "broad"):
        selected = [row for row in rows if row["metadata"]["resource_tier"] == tier]
        tier_effects[tier] = PANEL.hierarchical_effect(
            selected,
            agent_arm,
            raw_arm,
            samples=args.bootstrap_samples,
            seed=stable_seed(20260723, "prompt-vs-agent", tier),
            practical_margin=2.0,
        )
    language_differences = primary["language_mean_differences"]
    model = str(agent_manifest.get("model") or "gpt-5.6-luna")
    short_name = model.rsplit("/", 1)[-1].removeprefix("gpt-5.6-")
    model_label = f"GPT-5.6 {short_name.title()}"
    result = {
        "status": "complete",
        "raw_run_id": raw_run.name,
        "agent_run_id": agent_run.name,
        "question": (
            f"Does {model_label} improve when the exact raw top ten are supplied at "
            "launch and translation is gated on same-session agent research?"
            if staged
            else plan["question"]
        ),
        "raw_arm": raw_arm,
        "agent_arm": agent_arm,
        "model_label": model_label,
        "raw_label": f"Prompted {model_label} — full-corpus top ten",
        "agent_label": (
            f"{model_label} agent — preloaded top ten plus staged research"
            if staged
            else f"{model_label} agent — explore-first project"
        ),
        "staged_research": staged,
        "cells": cells,
        "primary_effect": primary,
        "confirmation_rule_passed": primary["mean_difference"] >= 2.0
        and primary["ci_low"] > 0,
        "language_wins": {
            "agent": sum(value > 0 for value in language_differences.values()),
            "prompted": sum(value < 0 for value in language_differences.values()),
            "ties": sum(value == 0 for value in language_differences.values()),
        },
        "tiers": tiers,
        "tier_effects": tier_effects,
        "operations": {
            "raw": {
                "reported_cost_usd": sum(
                    row["completion"].get("cost") or 0 for row in raw
                ),
                "mean_prompt_tokens": float(
                    np.mean([row["completion"].get("prompt_tokens", 0) for row in raw])
                ),
            },
            "agent": operational(
                sessions,
                [int(value) for value in plan["frozen_panel"]["line_numbers"]],
            ),
        },
        "per_translation_rows": rows,
    }
    (agent_run / "analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (agent_run / "report.md").write_text(render_report(result), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
