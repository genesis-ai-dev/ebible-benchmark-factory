#!/usr/bin/env python3
"""Evaluate backtranslation chrF as a selector over frozen forward candidates."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.sampling import stable_seed


def _bootstrap(values: list[float], seed: int, samples: int = 20_000):
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    draws = rng.choice(array, size=(samples, len(array)), replace=True).mean(axis=1)
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in (args.run / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    by_unit = defaultdict(list)
    for row in rows:
        by_unit[row["unit_id"]].append(row)
    if len(by_unit) != 10 or any(len(group) != 2 for group in by_unit.values()):
        raise ValueError("Expected ten complete candidate pairs")
    detail = []
    for unit_id, group in sorted(by_unit.items()):
        group.sort(key=lambda row: row["metadata"]["parent_arm"])
        selected = max(
            group,
            key=lambda row: (
                row["metrics"]["chrf"],
                row["metadata"]["parent_arm"] == "gold_20",
            ),
        )
        oracle = max(group, key=lambda row: row["metadata"]["parent_forward_chrf"])
        expected_forward = float(
            np.mean([row["metadata"]["parent_forward_chrf"] for row in group])
        )
        selected_forward = float(selected["metadata"]["parent_forward_chrf"])
        detail.append(
            {
                "unit_id": unit_id,
                "verse_reference": selected["metadata"]["verse_reference"],
                "selected_parent_arm": selected["metadata"]["parent_arm"],
                "selected_backtranslation_chrf": selected["metrics"]["chrf"],
                "selected_forward_chrf": selected_forward,
                "expected_forward_chrf": expected_forward,
                "selection_gain": selected_forward - expected_forward,
                "oracle_parent_arm": oracle["metadata"]["parent_arm"],
                "oracle_match": selected["trial_id"] == oracle["trial_id"],
                "candidates": [
                    {
                        "parent_arm": row["metadata"]["parent_arm"],
                        "parent_candidate": row["metadata"]["parent_candidate"],
                        "backtranslation": row["translated_text"],
                        "backtranslation_chrf": row["metrics"]["chrf"],
                        "forward_chrf": row["metadata"]["parent_forward_chrf"],
                    }
                    for row in group
                ],
            }
        )
    gains = [row["selection_gain"] for row in detail]
    result = {
        "status": "complete",
        "run_id": args.run.name,
        "units": len(detail),
        "selected_mean_forward_chrf": float(
            np.mean([row["selected_forward_chrf"] for row in detail])
        ),
        "expected_random_mean_forward_chrf": float(
            np.mean([row["expected_forward_chrf"] for row in detail])
        ),
        "selection_gain": float(np.mean(gains)),
        "selection_gain_ci": _bootstrap(
            gains, stable_seed(20260811, "cycle-selection")
        ),
        "positive_selections": sum(value > 0 for value in gains),
        "oracle_matches": sum(row["oracle_match"] for row in detail),
        "selected_gold_20": sum(
            row["selected_parent_arm"] == "gold_20" for row in detail
        ),
        "mean_backtranslation_chrf": float(
            np.mean([row["metrics"]["chrf"] for row in rows])
        ),
        "reported_cost": float(sum(row["completion"]["cost"] or 0 for row in rows)),
        "units_detail": detail,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
