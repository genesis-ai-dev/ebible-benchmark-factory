#!/usr/bin/env python3
"""Paired analysis for same-verse bridge context."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sacrebleu.metrics import CHRF

from ebiblebench.sampling import stable_seed


ARMS = ("gold_20", "odia_bridge", "hindi_bridge")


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
    scorer = CHRF(word_order=2)
    detail = []
    for unit_id, group in sorted(by_unit.items()):
        base = group["gold_20"]
        item = {
            "unit_id": unit_id,
            "verse_reference": base["metadata"]["verse_reference"],
            "source_text": base["source_text"],
            "reference_text": base["reference_text"],
            "outputs": {arm: group[arm]["translated_text"] for arm in ARMS},
            "chrf": {arm: group[arm]["metrics"]["chrf"] for arm in ARMS},
            "ter": {arm: group[arm]["metrics"]["ter"] for arm in ARMS},
            "odia_bridge_text": base["metadata"]["odia_bridge_text"],
            "hindi_bridge_text": base["metadata"]["hindi_bridge_text"],
        }
        for arm in ("odia_bridge", "hindi_bridge"):
            item[f"{arm}_minus_baseline"] = item["chrf"][arm] - item["chrf"]["gold_20"]
        item["odia_output_bridge_chrf"] = float(
            scorer.sentence_score(
                item["outputs"]["odia_bridge"], [item["odia_bridge_text"]]
            ).score
        )
        detail.append(item)
    effects = {}
    for arm in ("odia_bridge", "hindi_bridge"):
        differences = [row[f"{arm}_minus_baseline"] for row in detail]
        ter_improvements = [row["ter"]["gold_20"] - row["ter"][arm] for row in detail]
        effects[arm] = {
            "mean_chrf_difference": float(np.mean(differences)),
            "chrf_difference_ci": _bootstrap(
                differences, stable_seed(20260813, arm, "chrf")
            ),
            "positive_units": sum(value > 0 for value in differences),
            "mean_ter_improvement": float(np.mean(ter_improvements)),
            "ter_improvement_ci": _bootstrap(
                ter_improvements, stable_seed(20260813, arm, "ter")
            ),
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
        "mean_odia_output_bridge_chrf": float(
            np.mean([row["odia_output_bridge_chrf"] for row in detail])
        ),
        "units_detail": detail,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
