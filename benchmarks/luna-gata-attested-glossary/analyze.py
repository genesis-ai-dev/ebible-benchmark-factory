#!/usr/bin/env python3
"""Paired analysis for the compact attested-glossary screen."""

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
    by_unit = defaultdict(dict)
    for row in rows:
        by_unit[row["unit_id"]][row["arm"]] = row
    if len(by_unit) != 10 or any(len(arms) != 2 for arms in by_unit.values()):
        raise ValueError("Expected ten complete paired units")

    detail = []
    for unit_id, arms in sorted(by_unit.items()):
        baseline = arms["gold_20_fresh"]
        treatment = arms["attested_glossary"]
        detail.append(
            {
                "unit_id": unit_id,
                "verse_reference": baseline["metadata"]["verse_reference"],
                "source_text": baseline["source_text"],
                "reference_text": baseline["reference_text"],
                "baseline_output": baseline["translated_text"],
                "glossary_output": treatment["translated_text"],
                "glossary_entries": treatment["metadata"]["glossary_entries"],
                "baseline_chrf": baseline["metrics"]["chrf"],
                "glossary_chrf": treatment["metrics"]["chrf"],
                "chrf_difference": treatment["metrics"]["chrf"]
                - baseline["metrics"]["chrf"],
                "ter_improvement": baseline["metrics"]["ter"]
                - treatment["metrics"]["ter"],
            }
        )
    differences = [row["chrf_difference"] for row in detail]
    ter_improvements = [row["ter_improvement"] for row in detail]
    arms = ("gold_20_fresh", "attested_glossary")
    result = {
        "status": "complete",
        "run_id": args.run.name,
        "units": len(detail),
        "mean_chrf": {
            arm: float(np.mean([row["metrics"]["chrf"] for row in rows if row["arm"] == arm]))
            for arm in arms
        },
        "mean_ter": {
            arm: float(np.mean([row["metrics"]["ter"] for row in rows if row["arm"] == arm]))
            for arm in arms
        },
        "glossary_minus_baseline": float(np.mean(differences)),
        "glossary_minus_baseline_ci": _bootstrap(
            differences, stable_seed(20260808, "glossary-chrf")
        ),
        "positive_units": sum(value > 0 for value in differences),
        "ter_improvement": float(np.mean(ter_improvements)),
        "ter_improvement_ci": _bootstrap(
            ter_improvements, stable_seed(20260808, "glossary-ter")
        ),
        "mean_prompt_tokens": {
            arm: float(np.mean([row["completion"]["prompt_tokens"] for row in rows if row["arm"] == arm]))
            for arm in arms
        },
        "reported_cost": {
            arm: float(sum(row["completion"]["cost"] or 0 for row in rows if row["arm"] == arm))
            for arm in arms
        },
        "units_detail": detail,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
