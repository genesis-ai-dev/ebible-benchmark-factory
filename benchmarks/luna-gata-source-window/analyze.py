#!/usr/bin/env python3
"""Paired analysis for source-only English passage context."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.sampling import stable_seed


ARMS = ("gold_20", "source_window_3")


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
    by_unit = defaultdict(dict)
    for row in rows:
        by_unit[row["unit_id"]][row["arm"]] = row
    if len(by_unit) != 12 or any(set(group) != set(ARMS) for group in by_unit.values()):
        raise ValueError("Expected twelve complete paired units")
    detail = []
    for unit_id, group in sorted(by_unit.items()):
        base = group["gold_20"]
        treatment = group["source_window_3"]
        detail.append(
            {
                "unit_id": unit_id,
                "verse_reference": base["metadata"]["verse_reference"],
                "source_text": base["source_text"],
                "reference_text": base["reference_text"],
                "source_context": base["metadata"]["source_context"],
                "outputs": {arm: group[arm]["translated_text"] for arm in ARMS},
                "chrf": {arm: group[arm]["metrics"]["chrf"] for arm in ARMS},
                "ter": {arm: group[arm]["metrics"]["ter"] for arm in ARMS},
                "chrf_difference": treatment["metrics"]["chrf"]
                - base["metrics"]["chrf"],
                "ter_improvement": base["metrics"]["ter"]
                - treatment["metrics"]["ter"],
            }
        )
    differences = [row["chrf_difference"] for row in detail]
    ter_improvements = [row["ter_improvement"] for row in detail]
    result = {
        "status": "complete",
        "run_id": args.run.name,
        "units": len(detail),
        "mean_chrf": {
            arm: float(np.mean([row["metrics"]["chrf"] for row in rows if row["arm"] == arm]))
            for arm in ARMS
        },
        "mean_ter": {
            arm: float(np.mean([row["metrics"]["ter"] for row in rows if row["arm"] == arm]))
            for arm in ARMS
        },
        "mean_chrf_difference": float(np.mean(differences)),
        "chrf_difference_ci": _bootstrap(
            differences, stable_seed(20260815, "source-window", "chrf")
        ),
        "positive_units": sum(value > 0 for value in differences),
        "mean_ter_improvement": float(np.mean(ter_improvements)),
        "ter_improvement_ci": _bootstrap(
            ter_improvements, stable_seed(20260815, "source-window", "ter")
        ),
        "mean_prompt_tokens": {
            arm: float(np.mean([row["completion"]["prompt_tokens"] for row in rows if row["arm"] == arm]))
            for arm in ARMS
        },
        "reported_cost": {
            arm: float(sum(row["completion"]["cost"] or 0 for row in rows if row["arm"] == arm))
            for arm in ARMS
        },
        "units_detail": detail,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
