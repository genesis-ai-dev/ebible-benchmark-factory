#!/usr/bin/env python3
"""Paired analysis of Luna low reasoning versus reasoning disabled."""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.sampling import stable_seed


ARMS = ("reasoning_none", "reasoning_low")


def _bootstrap(values: list[float], seed: int, samples: int = 20_000):
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    draws = rng.choice(array, size=(samples, len(array)), replace=True).mean(axis=1)
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def _has_foreign_letters(text: str) -> bool:
    return any(
        unicodedata.category(character).startswith("L")
        and "ORIYA" not in unicodedata.name(character, "UNKNOWN")
        for character in text
    )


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
    if len(by_unit) != 15 or any(set(group) != set(ARMS) for group in by_unit.values()):
        raise ValueError("Expected fifteen complete paired units")
    detail = []
    for unit_id, group in sorted(by_unit.items()):
        none = group["reasoning_none"]
        low = group["reasoning_low"]
        detail.append(
            {
                "unit_id": unit_id,
                "verse_reference": none["metadata"]["verse_reference"],
                "source_text": none["source_text"],
                "reference_text": none["reference_text"],
                "outputs": {arm: group[arm]["translated_text"] for arm in ARMS},
                "chrf": {arm: group[arm]["metrics"]["chrf"] for arm in ARMS},
                "ter": {arm: group[arm]["metrics"]["ter"] for arm in ARMS},
                "reasoning_tokens": {
                    arm: group[arm]["completion"]["reasoning_tokens"] for arm in ARMS
                },
                "foreign_script": {
                    arm: _has_foreign_letters(group[arm]["translated_text"]) for arm in ARMS
                },
                "chrf_difference": low["metrics"]["chrf"] - none["metrics"]["chrf"],
                "ter_improvement": none["metrics"]["ter"] - low["metrics"]["ter"],
            }
        )
    differences = [row["chrf_difference"] for row in detail]
    ter_improvements = [row["ter_improvement"] for row in detail]
    low_reasoning_positive = sum(
        row["reasoning_tokens"]["reasoning_low"] > 0 for row in detail
    )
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
            differences, stable_seed(20260823, "reasoning", "chrf")
        ),
        "positive_units": sum(value > 0 for value in differences),
        "mean_ter_improvement": float(np.mean(ter_improvements)),
        "ter_improvement_ci": _bootstrap(
            ter_improvements, stable_seed(20260823, "reasoning", "ter")
        ),
        "mean_reasoning_tokens": {
            arm: float(np.mean([row["completion"]["reasoning_tokens"] for row in rows if row["arm"] == arm]))
            for arm in ARMS
        },
        "low_reasoning_units_with_reported_reasoning_tokens": low_reasoning_positive,
        "foreign_script_units": {
            arm: sum(row["foreign_script"][arm] for row in detail) for arm in ARMS
        },
        "mean_prompt_tokens": {
            arm: float(np.mean([row["completion"]["prompt_tokens"] for row in rows if row["arm"] == arm]))
            for arm in ARMS
        },
        "mean_completion_tokens": {
            arm: float(np.mean([row["completion"]["completion_tokens"] for row in rows if row["arm"] == arm]))
            for arm in ARMS
        },
        "reported_cost": {
            arm: float(sum(row["completion"]["cost"] or 0 for row in rows if row["arm"] == arm))
            for arm in ARMS
        },
        "promising_numeric": (
            float(np.mean(differences)) >= 1.0
            and sum(value > 0 for value in differences) >= 10
            and float(np.mean(ter_improvements)) >= 0.0
            and low_reasoning_positive >= 12
        ),
        "units_detail": detail,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
