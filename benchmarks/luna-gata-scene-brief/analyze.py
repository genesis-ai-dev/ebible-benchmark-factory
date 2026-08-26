#!/usr/bin/env python3
"""Paired analysis for the Gata' scene-brief screen."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.sampling import stable_seed


ARMS = ("cell_fewshot", "span_fewshot", "scene_brief")
PRIMARY = ("span_fewshot", "scene_brief")


def _bootstrap_pairs(values: list[float], seed: int, samples: int = 20_000):
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    draws = rng.choice(array, size=(samples, len(array)), replace=True).mean(axis=1)
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def _bootstrap_spans(span_diffs: list[list[float]], seed: int, samples: int = 20_000):
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        chosen = rng.integers(0, len(span_diffs), size=len(span_diffs))
        values = [value for index in chosen for value in span_diffs[index]]
        draws.append(float(np.mean(values)))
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
                "span_id": base["metadata"]["span_id"],
                "genre": base["metadata"]["genre"],
                "verse_reference": base["metadata"]["verse_reference"],
                "source_text": base["source_text"],
                "reference_text": base["reference_text"],
                "outputs": {arm: group[arm]["translated_text"] for arm in ARMS},
                "chrf": {arm: group[arm]["metrics"]["chrf"] for arm in ARMS},
                "ter": {arm: group[arm]["metrics"]["ter"] for arm in ARMS},
                "scene_minus_span": treatment["metrics"]["chrf"] - base["metrics"]["chrf"],
                "span_minus_cell": base["metrics"]["chrf"]
                - group["cell_fewshot"]["metrics"]["chrf"],
                "ter_span_minus_scene": base["metrics"]["ter"]
                - treatment["metrics"]["ter"],
                "scene_brief": treatment["metadata"].get("scene_brief"),
                "ambiguity_register": treatment["metadata"].get("ambiguity_register"),
            }
        )

    by_span = defaultdict(list)
    for row in verses:
        by_span[row["span_id"]].append(row)
    spans = []
    for span_id, group in sorted(by_span.items()):
        spans.append(
            {
                "span_id": span_id,
                "genre": group[0]["genre"],
                "references": [row["verse_reference"] for row in group],
                "mean_chrf": {
                    arm: float(np.mean([row["chrf"][arm] for row in group]))
                    for arm in ARMS
                },
                "scene_minus_span": float(np.mean([row["scene_minus_span"] for row in group])),
            }
        )

    verse_diffs = [row["scene_minus_span"] for row in verses]
    span_clustered = [[row["scene_minus_span"] for row in group] for group in by_span.values()]
    ter_improvements = [row["ter_span_minus_scene"] for row in verses]
    result = {
        "status": "complete",
        "run_id": args.run.name,
        "verse_count": len(verses),
        "span_count": len(spans),
        "mean_chrf": {
            arm: float(np.mean([row["chrf"][arm] for row in verses])) for arm in ARMS
        },
        "mean_ter": {
            arm: float(np.mean([row["ter"][arm] for row in verses])) for arm in ARMS
        },
        "primary": {
            "estimand": "scene_brief minus span_fewshot, paired verse chrF",
            "mean": float(np.mean(verse_diffs)),
            "verse_bootstrap_ci": _bootstrap_pairs(
                verse_diffs, stable_seed(20260825, "scene-brief", "verse")
            ),
            "span_clustered_ci": _bootstrap_spans(
                span_clustered, stable_seed(20260825, "scene-brief", "span")
            ),
            "positive_verses": sum(value > 0 for value in verse_diffs),
            "positive_spans": sum(row["scene_minus_span"] > 0 for row in spans),
        },
        "span_minus_cell": {
            "mean": float(np.mean([row["span_minus_cell"] for row in verses])),
            "ci": _bootstrap_pairs(
                [row["span_minus_cell"] for row in verses],
                stable_seed(20260825, "scene-brief", "span-cell"),
            ),
        },
        "mean_ter_improvement_span_minus_scene": float(np.mean(ter_improvements)),
        "ter_improvement_ci": _bootstrap_pairs(
            ter_improvements, stable_seed(20260825, "scene-brief", "ter")
        ),
        "equal_span_mean_scene_minus_span": float(
            np.mean([row["scene_minus_span"] for row in spans])
        ),
        "mean_prompt_tokens": {
            arm: float(
                np.mean(
                    [row["completion"]["prompt_tokens"] for row in rows if row["arm"] == arm]
                )
            )
            for arm in ARMS
        },
        "reported_cost": {
            arm: float(
                sum(row["completion"]["cost"] or 0 for row in rows if row["arm"] == arm)
            )
            for arm in ARMS
        },
        "spans": spans,
        "verses": verses,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
