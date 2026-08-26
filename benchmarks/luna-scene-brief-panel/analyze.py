#!/usr/bin/env python3
"""Language-clustered analysis for the scene-brief panel."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.sampling import stable_seed


ARMS = ("span_fewshot", "scene_brief")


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
        if row["arm"] in ARMS:
            by_unit[row["unit_id"]][row["arm"]] = row
    if any(set(group) != set(ARMS) for group in by_unit.values()):
        raise ValueError("Incomplete paired units")

    verses = []
    for unit_id, group in sorted(by_unit.items()):
        base = group["span_fewshot"]
        treatment = group["scene_brief"]
        verses.append(
            {
                "unit_id": unit_id,
                "language_code": base["metadata"]["language_code"],
                "language_name": base["metadata"]["language_name"],
                "span_id": base["metadata"]["span_id"],
                "genre": base["metadata"]["genre"],
                "verse_reference": base["metadata"]["verse_reference"],
                "chrf": {arm: group[arm]["metrics"]["chrf"] for arm in ARMS},
                "ter": {arm: group[arm]["metrics"]["ter"] for arm in ARMS},
                "scene_minus_span": treatment["metrics"]["chrf"] - base["metrics"]["chrf"],
                "ter_span_minus_scene": base["metrics"]["ter"] - treatment["metrics"]["ter"],
                "outputs": {arm: group[arm]["translated_text"] for arm in ARMS},
                "empty": {
                    arm: not group[arm]["translated_text"].strip() for arm in ARMS
                },
            }
        )

    by_language = defaultdict(list)
    for row in verses:
        by_language[row["language_code"]].append(row)
    languages = []
    for code, group in sorted(by_language.items()):
        languages.append(
            {
                "language_code": code,
                "language_name": group[0]["language_name"],
                "verses": len(group),
                "mean_chrf": {
                    arm: float(np.mean([row["chrf"][arm] for row in group]))
                    for arm in ARMS
                },
                "scene_minus_span": float(np.mean([row["scene_minus_span"] for row in group])),
                "positive_verses": sum(row["scene_minus_span"] > 0 for row in group),
            }
        )
    language_diffs = [row["scene_minus_span"] for row in languages]
    verse_diffs = [row["scene_minus_span"] for row in verses]
    ter_improvements = [row["ter_span_minus_scene"] for row in verses]
    result = {
        "status": "complete",
        "run_id": args.run.name,
        "language_count": len(languages),
        "verse_count": len(verses),
        "mean_chrf": {
            arm: float(np.mean([row["chrf"][arm] for row in verses])) for arm in ARMS
        },
        "equal_language_mean_chrf": {
            arm: float(np.mean([row["mean_chrf"][arm] for row in languages]))
            for arm in ARMS
        },
        "primary": {
            "estimand": "equal-language mean of scene_brief minus span_fewshot",
            "mean": float(np.mean(language_diffs)),
            "language_clustered_ci": _bootstrap(
                language_diffs, stable_seed(20260826, "scene-brief-panel", "language")
            ),
            "positive_languages": sum(value > 0 for value in language_diffs),
            "verse_mean": float(np.mean(verse_diffs)),
            "verse_ci": _bootstrap(
                verse_diffs, stable_seed(20260826, "scene-brief-panel", "verse")
            ),
            "positive_verses": sum(value > 0 for value in verse_diffs),
        },
        "mean_ter": {
            arm: float(np.mean([row["ter"][arm] for row in verses])) for arm in ARMS
        },
        "mean_ter_improvement_span_minus_scene": float(np.mean(ter_improvements)),
        "reported_cost": {
            arm: float(sum(row["completion"]["cost"] or 0 for row in rows if row["arm"] == arm))
            for arm in ARMS
        },
        "empty_outputs": {
            arm: sum(row["empty"][arm] for row in verses) for arm in ARMS
        },
        "languages": languages,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
