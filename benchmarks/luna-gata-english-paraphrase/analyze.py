#!/usr/bin/env python3
"""Paired analysis for same-verse English alternate renderings."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.sampling import stable_seed


ARMS = ("gold_20", "fbv_reference", "pev_paraphrase")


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
    if len(by_unit) != 10 or any(set(group) != set(ARMS) for group in by_unit.values()):
        raise ValueError("Expected ten complete three-arm units")
    detail = []
    for unit_id, group in sorted(by_unit.items()):
        base = group["gold_20"]
        item = {
            "unit_id": unit_id,
            "verse_reference": base["metadata"]["verse_reference"],
            "source_text": base["source_text"],
            "reference_text": base["reference_text"],
            "fbv_reference_text": base["metadata"]["fbv_reference_text"],
            "pev_reference_text": base["metadata"]["pev_reference_text"],
            "outputs": {arm: group[arm]["translated_text"] for arm in ARMS},
            "chrf": {arm: group[arm]["metrics"]["chrf"] for arm in ARMS},
            "ter": {arm: group[arm]["metrics"]["ter"] for arm in ARMS},
            "output_words": {
                arm: len(group[arm]["translated_text"].split()) for arm in ARMS
            },
        }
        for arm in ("fbv_reference", "pev_paraphrase"):
            item[f"{arm}_minus_baseline"] = item["chrf"][arm] - item["chrf"]["gold_20"]
        detail.append(item)
    effects = {}
    for arm in ("fbv_reference", "pev_paraphrase"):
        differences = [row[f"{arm}_minus_baseline"] for row in detail]
        ter_improvements = [row["ter"]["gold_20"] - row["ter"][arm] for row in detail]
        length_changes = [row["output_words"][arm] - row["output_words"]["gold_20"] for row in detail]
        effects[arm] = {
            "mean_chrf_difference": float(np.mean(differences)),
            "chrf_difference_ci": _bootstrap(
                differences, stable_seed(20260817, arm, "chrf")
            ),
            "positive_units": sum(value > 0 for value in differences),
            "mean_ter_improvement": float(np.mean(ter_improvements)),
            "ter_improvement_ci": _bootstrap(
                ter_improvements, stable_seed(20260817, arm, "ter")
            ),
            "mean_output_word_change": float(np.mean(length_changes)),
        }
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
        "effects_vs_baseline": effects,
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
