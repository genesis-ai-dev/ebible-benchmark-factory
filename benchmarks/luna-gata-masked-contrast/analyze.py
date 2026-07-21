#!/usr/bin/env python3
"""Paired analysis for the Gata' masked-contrast screen."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ARMS = ("gold_20", "gold_26", "masked_contrast")


def _interval(values: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = values[
        rng.integers(0, len(values), size=(20_000, len(values)))
    ].mean(axis=1)
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in (args.run.expanduser().resolve() / "trials.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    if len(rows) != 30 or any(row["completion"]["error"] for row in rows):
        raise ValueError("Expected thirty successful rows")
    by_unit = defaultdict(dict)
    for row in rows:
        by_unit[row["unit_id"]][row["arm"]] = row
    if len(by_unit) != 10 or any(set(unit) != set(ARMS) for unit in by_unit.values()):
        raise ValueError("Expected ten complete paired units")

    detail = []
    for unit_id, unit in sorted(by_unit.items()):
        detail.append(
            {
                "unit_id": unit_id,
                "verse_reference": unit["gold_20"]["metadata"]["verse_reference"],
                "source_text": unit["gold_20"]["source_text"],
                "outputs": {arm: unit[arm]["translated_text"] for arm in ARMS},
                "chrf": {arm: unit[arm]["metrics"]["chrf"] for arm in ARMS},
                "ter": {arm: unit[arm]["metrics"]["ter"] for arm in ARMS},
                "masked_minus_gold_26": unit["masked_contrast"]["metrics"]["chrf"]
                - unit["gold_26"]["metrics"]["chrf"],
                "masked_minus_gold_20": unit["masked_contrast"]["metrics"]["chrf"]
                - unit["gold_20"]["metrics"]["chrf"],
                "gold_26_minus_gold_20": unit["gold_26"]["metrics"]["chrf"]
                - unit["gold_20"]["metrics"]["chrf"],
            }
        )

    def values(key):
        return np.asarray([row[key] for row in detail], dtype=float)

    primary = values("masked_minus_gold_26")
    versus_20 = values("masked_minus_gold_20")
    extra = values("gold_26_minus_gold_20")
    masked_ter_gain = np.asarray(
        [row["ter"]["gold_26"] - row["ter"]["masked_contrast"] for row in detail]
    )
    payload = {
        "status": "complete",
        "run_id": args.run.expanduser().resolve().name,
        "units": len(detail),
        "mean_chrf": {
            arm: float(np.mean([row["chrf"][arm] for row in detail])) for arm in ARMS
        },
        "mean_ter": {
            arm: float(np.mean([row["ter"][arm] for row in detail])) for arm in ARMS
        },
        "masked_minus_gold_26": float(primary.mean()),
        "masked_minus_gold_26_ci": _interval(primary, 20260806),
        "masked_positive_units_vs_gold_26": int((primary > 0).sum()),
        "masked_ter_improvement_vs_gold_26": float(masked_ter_gain.mean()),
        "masked_ter_improvement_vs_gold_26_ci": _interval(masked_ter_gain, 20260807),
        "masked_minus_gold_20": float(versus_20.mean()),
        "masked_minus_gold_20_ci": _interval(versus_20, 20260808),
        "gold_26_minus_gold_20": float(extra.mean()),
        "gold_26_minus_gold_20_ci": _interval(extra, 20260809),
        "mean_prompt_tokens": {
            arm: float(np.mean([unit[arm]["completion"]["prompt_tokens"] for unit in by_unit.values()]))
            for arm in ARMS
        },
        "reported_cost": {
            arm: float(sum((unit[arm]["completion"]["cost"] or 0.0) for unit in by_unit.values()))
            for arm in ARMS
        },
        "units_detail": detail,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
