#!/usr/bin/env python3
"""Analyze one-time retries without overwriting the preregistered primary result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ebiblebench.sampling import stable_seed

import analyze as primary_analysis
from project import load_jsonl, load_plan


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("primary_run", type=Path)
    parser.add_argument("diagnostic_run", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    args = parser.parse_args()
    primary_run = args.primary_run.expanduser().resolve()
    diagnostic_run = args.diagnostic_run.expanduser().resolve()
    plan = load_plan()
    primary_sessions = load_jsonl(primary_run / "sessions.jsonl")
    diagnostic_sessions = load_jsonl(diagnostic_run / "sessions.jsonl")
    failed_ids = {
        row["session_id"] for row in primary_sessions if row.get("failure")
    }
    diagnostic_ids = {row["session_id"] for row in diagnostic_sessions}
    if diagnostic_ids != failed_ids:
        raise ValueError(
            "Diagnostic sessions must exactly match the failed primary sessions"
        )
    if any(row.get("failure") for row in diagnostic_sessions):
        raise ValueError("A diagnostic retry also failed")
    replacements = {row["session_id"]: row for row in diagnostic_sessions}
    repaired_sessions = [
        replacements.get(row["session_id"], row) for row in primary_sessions
    ]
    rows = primary_analysis.agent_rows(repaired_sessions, plan)
    rows += primary_analysis.comparator_rows(plan)
    contrasts = {
        "project_minus_static": ("codex_project", "codex_static"),
        "static_minus_raw_luna": ("codex_static", "luna56"),
        "project_minus_raw_luna": ("codex_project", "luna56"),
        "project_minus_fable": ("codex_project", "fable"),
        "project_minus_sonnet": ("codex_project", "sonnet"),
    }
    payload = {
        "status": "complete",
        "analysis_type": "post-hoc one-time failure-replacement diagnostic",
        "does_not_replace_primary": True,
        "primary_run_id": primary_run.name,
        "diagnostic_run_id": diagnostic_run.name,
        "replaced_session_ids": sorted(diagnostic_ids),
        "cells": {
            arm: primary_analysis.PANEL.macro_cell(rows, arm, 10)
            for arm in (
                "codex_project",
                "codex_static",
                "luna56",
                "fable",
                "sonnet",
            )
        },
        "effects": {
            key: primary_analysis.PANEL.hierarchical_effect(
                rows,
                treatment,
                baseline,
                samples=args.bootstrap_samples,
                seed=stable_seed(20260722, "diagnostic-replacement", key),
                practical_margin=2.0,
            )
            for key, (treatment, baseline) in contrasts.items()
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
