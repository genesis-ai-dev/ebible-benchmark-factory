#!/usr/bin/env python3
"""Compare staged-agent gains between two models on the shared panel."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.sampling import stable_seed


def paired_deltas(analysis: dict) -> dict[str, dict[str, float]]:
    raw_arm = analysis["raw_arm"]
    agent_arm = analysis["agent_arm"]
    scores: dict[str, dict[str, float]] = defaultdict(dict)
    languages = {}
    for row in analysis["per_translation_rows"]:
        scores[row["unit_id"]][row["arm"]] = float(row["metrics"]["chrf"])
        languages[row["unit_id"]] = row["metadata"]["language_code"]
    by_language: dict[str, dict[str, float]] = defaultdict(dict)
    for unit_id, cells in scores.items():
        if set(cells) != {raw_arm, agent_arm}:
            raise ValueError(f"Incomplete paired unit: {unit_id}")
        by_language[languages[unit_id]][unit_id] = cells[agent_arm] - cells[raw_arm]
    if any(len(values) != 3 for values in by_language.values()):
        raise ValueError("Expected three paired verses per language")
    return dict(by_language)


def interaction(
    luna: dict[str, dict[str, float]],
    terra: dict[str, dict[str, float]],
    *,
    samples: int,
) -> dict:
    if set(luna) != set(terra):
        raise ValueError("Model analyses use different language panels")
    languages = sorted(luna)
    differences = {}
    for language in languages:
        if set(luna[language]) != set(terra[language]):
            raise ValueError(f"Model analyses use different tasks for {language}")
        differences[language] = [
            terra[language][unit_id] - luna[language][unit_id]
            for unit_id in sorted(luna[language])
        ]
    language_means = {
        language: float(np.mean(values))
        for language, values in differences.items()
    }
    point = float(np.mean(list(language_means.values())))
    generator = np.random.default_rng(
        stable_seed(20260723, "terra-minus-luna-agent-gain")
    )
    draws = np.empty(samples)
    for draw in range(samples):
        sampled_languages = generator.choice(languages, size=len(languages), replace=True)
        sampled_means = []
        for language in sampled_languages:
            values = differences[str(language)]
            sampled_means.append(
                float(np.mean(generator.choice(values, size=len(values), replace=True)))
            )
        draws[draw] = float(np.mean(sampled_means))
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "estimand": "(Terra staged agent - Terra prompted) - (Luna staged agent - Luna prompted), equal language weight",
        "mean_difference": point,
        "ci_low": float(low),
        "ci_high": float(high),
        "probability_interaction_leq_zero": float(np.mean(draws <= 0)),
        "languages": len(languages),
        "paired_verses": sum(len(values) for values in differences.values()),
        "language_mean_interactions": language_means,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("luna_analysis", type=Path)
    parser.add_argument("terra_analysis", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=30_000)
    args = parser.parse_args()
    luna = json.loads(args.luna_analysis.read_text(encoding="utf-8"))
    terra = json.loads(args.terra_analysis.read_text(encoding="utf-8"))
    payload = {
        "status": "complete",
        "luna_analysis": str(args.luna_analysis),
        "terra_analysis": str(args.terra_analysis),
        "luna_agent_effect": luna["primary_effect"],
        "terra_agent_effect": terra["primary_effect"],
        "model_by_harness_interaction": interaction(
            paired_deltas(luna),
            paired_deltas(terra),
            samples=args.bootstrap_samples,
        ),
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
