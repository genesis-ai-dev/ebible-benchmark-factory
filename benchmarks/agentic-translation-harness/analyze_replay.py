#!/usr/bin/env python3
"""Compare the raw retrieval replay with the completed agent arms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ebiblebench.sampling import stable_seed

import analyze as primary_analysis
from project import load_jsonl, load_plan


def replay_rows(run: Path) -> list[dict]:
    rows = load_jsonl(run / "trials.jsonl")
    if len(rows) != 24:
        raise ValueError(f"Expected 24 replay calls; got {len(rows)}")
    if {row["completion"]["actual_model"] for row in rows} != {
        "openai/gpt-5.6-luna"
    }:
        raise ValueError("Replay provider did not return exact GPT-5.6 Luna")
    if any(row["completion"].get("reasoning_tokens") for row in rows):
        raise ValueError("Replay unexpectedly used reasoning tokens")
    if any(
        row["source_text"] not in row["messages"][-1]["content"] for row in rows
    ):
        raise ValueError("A replay prompt omitted its final source")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("primary_run", type=Path)
    parser.add_argument("diagnostic_run", type=Path)
    parser.add_argument("replay_run", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    args = parser.parse_args()
    plan = load_plan()
    primary_sessions = load_jsonl(args.primary_run / "sessions.jsonl")
    diagnostics = load_jsonl(args.diagnostic_run / "sessions.jsonl")
    replacements = {row["session_id"]: row for row in diagnostics}
    repaired = [
        replacements.get(row["session_id"], row) for row in primary_sessions
    ]
    rows = primary_analysis.agent_rows(repaired, plan)
    rows += primary_analysis.comparator_rows(plan)
    rows += replay_rows(args.replay_run)
    arms = (
        "codex_project",
        "codex_static",
        "retrieval_replay",
        "luna56",
        "fable",
        "sonnet",
    )
    contrasts = {
        "project_minus_replay": ("codex_project", "retrieval_replay"),
        "replay_minus_raw_luna": ("retrieval_replay", "luna56"),
        "project_minus_static": ("codex_project", "codex_static"),
        "static_minus_raw_luna": ("codex_static", "luna56"),
    }
    replay_only = [row for row in rows if row["arm"] == "retrieval_replay"]
    payload = {
        "status": "complete",
        "analysis_type": "post-hoc retrieval replay decomposition",
        "does_not_replace_primary": True,
        "cells": {
            arm: primary_analysis.PANEL.macro_cell(rows, arm, 10) for arm in arms
        },
        "effects": {
            key: primary_analysis.PANEL.hierarchical_effect(
                rows,
                treatment,
                baseline,
                samples=args.bootstrap_samples,
                seed=stable_seed(20260722, "retrieval-replay", key),
                practical_margin=2.0,
            )
            for key, (treatment, baseline) in contrasts.items()
        },
        "replay": {
            "failures": sum(
                bool(row["completion"].get("error")) for row in replay_only
            ),
            "reported_cost_usd": sum(
                row["completion"].get("cost") or 0 for row in replay_only
            ),
            "mean_example_overlap_with_original_ten": sum(
                row["metadata"]["example_overlap"] for row in replay_only
            )
            / len(replay_only),
            "per_unit_example_overlap": {
                row["unit_id"]: row["metadata"]["example_overlap"]
                for row in replay_only
            },
        },
    }
    output = args.replay_run / "combined_analysis.json"
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
