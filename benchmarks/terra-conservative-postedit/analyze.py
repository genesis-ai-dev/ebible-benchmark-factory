#!/usr/bin/env python3
"""Analyze baseline, no-tools review, and conservative agent review."""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.sampling import stable_seed

from design import AGENT_ARM, BASELINE_ARM, HERE, REVIEW_ARM, base_plan, baseline_rows


PANEL_PATH = HERE.parent / "low-resource-panel" / "analyze.py"
SPEC = importlib.util.spec_from_file_location("postedit_panel_analysis", PANEL_PATH)
assert SPEC and SPEC.loader
PANEL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PANEL)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def agent_rows(sessions: list[dict], plan: dict) -> list[dict]:
    metadata = {row["code"]: row for row in plan["language_panel"]}
    drafts = {row["unit_id"]: row for row in baseline_rows()}
    rows = []
    for session in sessions:
        code = session["language_code"]
        language = metadata[code]
        usage = session.get("trace_summary", {}).get("usage", {})
        decisions = {
            int(row["line_number"]): row
            for row in session.get("postedit_evidence", {}).get("behavior", [])
        }
        for translation in session["translations"]:
            unit_id = translation["task_id"]
            baseline = drafts[unit_id]
            rows.append(
                {
                    "trial_id": f"{AGENT_ARM}|{unit_id}",
                    "unit_id": unit_id,
                    "arm": AGENT_ARM,
                    "source_text": translation["source_text"],
                    "reference_text": translation["reference_text"],
                    "translated_text": translation["translated_text"],
                    "metrics": translation["metrics"],
                    "metadata": {
                        **baseline["metadata"],
                        "baseline_draft": baseline["translated_text"],
                        "baseline_chrf": baseline["metrics"]["chrf"],
                        "postedit_decision": decisions.get(
                            int(translation["line_number"]), {}
                        ).get("decision"),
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


def macro_by_language(rows: list[dict], arm: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["arm"] == arm:
            grouped[row["metadata"]["language_code"]].append(row["metrics"]["chrf"])
    return {code: float(np.mean(scores)) for code, scores in grouped.items()}


def wins(rows: list[dict], treatment: str, baseline: str) -> dict:
    a = macro_by_language(rows, treatment)
    b = macro_by_language(rows, baseline)
    differences = {code: a[code] - b[code] for code in sorted(a)}
    return {
        "treatment": sum(value > 1e-12 for value in differences.values()),
        "baseline": sum(value < -1e-12 for value in differences.values()),
        "ties": sum(abs(value) <= 1e-12 for value in differences.values()),
        "language_mean_differences": differences,
    }


def change_summary(rows: list[dict], arm: str) -> dict:
    selected = [row for row in rows if row["arm"] == arm]
    changed = [
        row
        for row in selected
        if row["translated_text"] != row["metadata"]["baseline_draft"]
    ]
    deltas = [row["metrics"]["chrf"] - row["metadata"]["baseline_chrf"] for row in changed]
    return {
        "translations": len(selected),
        "changed": len(changed),
        "retained": len(selected) - len(changed),
        "retention_rate": (len(selected) - len(changed)) / len(selected),
        "mean_chrf_change_on_changed_outputs": float(np.mean(deltas)) if deltas else 0.0,
        "changed_outputs_improved": sum(value > 1e-12 for value in deltas),
        "changed_outputs_harmed": sum(value < -1e-12 for value in deltas),
        "changed_outputs_tied": sum(abs(value) <= 1e-12 for value in deltas),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("review_run", type=Path)
    parser.add_argument("agent_run", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=30_000)
    args = parser.parse_args()
    plan = base_plan()
    baseline = baseline_rows()
    review = load_jsonl(args.review_run / "trials.jsonl")
    sessions = load_jsonl(args.agent_run / "sessions.jsonl")
    if len(baseline) != 36 or len(review) != 36 or len(sessions) != 12:
        raise ValueError("Full analysis requires 36 baseline, 36 review, and 12 agent rows")
    for row in baseline:
        row["metadata"] = {
            **row["metadata"],
            "baseline_draft": row["translated_text"],
            "baseline_chrf": row["metrics"]["chrf"],
        }
    rows = baseline + review + agent_rows(sessions, plan)
    arms = (BASELINE_ARM, REVIEW_ARM, AGENT_ARM)
    cells = {arm: PANEL.macro_cell(rows, arm, 10) for arm in arms}
    comparisons = {}
    for key, treatment, control in (
        ("no_tools_minus_baseline", REVIEW_ARM, BASELINE_ARM),
        ("agent_minus_baseline", AGENT_ARM, BASELINE_ARM),
        ("agent_minus_no_tools", AGENT_ARM, REVIEW_ARM),
    ):
        comparisons[key] = PANEL.hierarchical_effect(
            rows,
            treatment,
            control,
            samples=args.bootstrap_samples,
            seed=stable_seed(20260724, "conservative-postedit", key),
            practical_margin=2.0,
        )
    tier_effects = {}
    for tier in ("sparse", "moderate", "broad"):
        selected = [row for row in rows if row["metadata"]["resource_tier"] == tier]
        tier_effects[tier] = {
            "agent_minus_baseline": PANEL.hierarchical_effect(
                selected,
                AGENT_ARM,
                BASELINE_ARM,
                samples=args.bootstrap_samples,
                seed=stable_seed(20260724, "postedit-tier", tier, "agent"),
                practical_margin=2.0,
            ),
            "agent_minus_no_tools": PANEL.hierarchical_effect(
                selected,
                AGENT_ARM,
                REVIEW_ARM,
                samples=args.bootstrap_samples,
                seed=stable_seed(20260724, "postedit-tier", tier, "research"),
                practical_margin=2.0,
            ),
        }
    review_cost = sum(float(row["completion"].get("cost") or 0) for row in review)
    result = {
        "status": "complete",
        "review_run_id": args.review_run.name,
        "agent_run_id": args.agent_run.name,
        "arms": list(arms),
        "cells": cells,
        "comparisons": comparisons,
        "language_wins": {
            "no_tools_vs_baseline": wins(rows, REVIEW_ARM, BASELINE_ARM),
            "agent_vs_baseline": wins(rows, AGENT_ARM, BASELINE_ARM),
            "agent_vs_no_tools": wins(rows, AGENT_ARM, REVIEW_ARM),
        },
        "change_behavior": {
            REVIEW_ARM: change_summary(rows, REVIEW_ARM),
            AGENT_ARM: change_summary(rows, AGENT_ARM),
            "agent_decisions": {
                "keep": sum(
                    item.get("decision") == "keep"
                    for session in sessions
                    for item in session.get("postedit_evidence", {}).get("behavior", [])
                ),
                "revise": sum(
                    item.get("decision") == "revise"
                    for session in sessions
                    for item in session.get("postedit_evidence", {}).get("behavior", [])
                ),
            },
        },
        "tier_effects": tier_effects,
        "operations": {
            "review_cost_usd": review_cost,
            "agent_mean_elapsed_seconds": float(np.mean([row["elapsed_seconds"] for row in sessions])),
            "agent_mean_input_tokens": float(np.mean([
                row.get("trace_summary", {}).get("usage", {}).get("input_tokens", 0)
                for row in sessions
            ])),
            "agent_mean_tool_calls": float(np.mean([
                row.get("trace_summary", {}).get("tool_call_count", 0)
                for row in sessions
            ])),
            "agent_mean_search_invocations": float(np.mean([
                row.get("search_invocations", 0) for row in sessions
            ])),
            "agent_failures": sum(bool(row.get("failure")) for row in sessions),
            "agent_retries": sum(row.get("attempts_executed", 1) > 1 for row in sessions),
        },
        "per_translation_rows": rows,
    }
    output = args.agent_run / "analysis.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
