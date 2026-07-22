#!/usr/bin/env python3
"""Analyze one-time failure retries without replacing the primary result."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from ebiblebench.sampling import stable_seed


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "exploration_primary_analysis", HERE / "analyze.py"
)
assert SPEC is not None and SPEC.loader is not None
ANALYSIS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYSIS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("primary_run", type=Path)
    parser.add_argument("diagnostic_run", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    args = parser.parse_args()
    primary_run = args.primary_run.expanduser().resolve()
    diagnostic_run = args.diagnostic_run.expanduser().resolve()
    primary = ANALYSIS.load_jsonl(primary_run / "sessions.jsonl")
    diagnostic = ANALYSIS.load_jsonl(diagnostic_run / "sessions.jsonl")
    failed_ids = {row["session_id"] for row in primary if row.get("failure")}
    diagnostic_ids = {row["session_id"] for row in diagnostic}
    if diagnostic_ids != failed_ids:
        raise ValueError("Diagnostic sessions must exactly match primary failures")
    if any(row.get("failure") for row in diagnostic):
        raise ValueError("A diagnostic retry also failed")
    replacement = {row["session_id"]: row for row in diagnostic}
    repaired = [replacement.get(row["session_id"], row) for row in primary]
    plan = ANALYSIS.execution_plan()
    rows = ANALYSIS.agent_rows(repaired, plan)
    replay_path = (
        HERE / plan["instruction_study"]["parent"]["retrieval_replay_run"]
    ).resolve()
    rows += ANALYSIS.load_jsonl(replay_path / "trials.jsonl")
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
    payload = {
        "status": "complete",
        "analysis_type": "post-hoc one-time failure-replacement diagnostic",
        "does_not_replace_primary": True,
        "primary_run_id": primary_run.name,
        "diagnostic_run_id": diagnostic_run.name,
        "replaced_session_ids": sorted(diagnostic_ids),
        "cells": {
            arm: ANALYSIS.BASE.PANEL.macro_cell(rows, arm, 10)
            for arm in (*ANALYSIS.ARMS, "retrieval_replay")
        },
        "effects": {
            key: ANALYSIS.BASE.PANEL.hierarchical_effect(
                rows,
                treatment,
                baseline,
                samples=args.bootstrap_samples,
                seed=stable_seed(20260722, "exploration-diagnostic", key),
                practical_margin=2.0,
            )
            for key, (treatment, baseline) in contrasts.items()
        },
        "operations": {
            arm: ANALYSIS.operational(repaired, arm) for arm in ANALYSIS.ARMS
        },
    }
    output = diagnostic_run / "replacement_sensitivity.json"
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
