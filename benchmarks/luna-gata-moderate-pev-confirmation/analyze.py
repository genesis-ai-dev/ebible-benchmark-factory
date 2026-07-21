#!/usr/bin/env python3
"""Paired analysis for the moderate-expansion PEV confirmation."""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.sampling import stable_seed


ARMS = ("gold_20", "pev_paraphrase")


def _bootstrap(values: list[float], seed: int, samples: int = 20_000):
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    draws = rng.choice(array, size=(samples, len(array)), replace=True).mean(axis=1)
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def _foreign_letters(text: str) -> list[dict[str, str]]:
    found = []
    seen = set()
    for character in text:
        if not unicodedata.category(character).startswith("L"):
            continue
        name = unicodedata.name(character, "UNKNOWN")
        if "ORIYA" in name or character in seen:
            continue
        seen.add(character)
        found.append(
            {"character": character, "codepoint": f"U+{ord(character):04X}", "name": name}
        )
    return found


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
    if len(by_unit) != 24 or any(set(group) != set(ARMS) for group in by_unit.values()):
        raise ValueError("Expected twenty-four complete paired units")
    detail = []
    for unit_id, group in sorted(by_unit.items()):
        base = group["gold_20"]
        treatment = group["pev_paraphrase"]
        detail.append(
            {
                "unit_id": unit_id,
                "verse_reference": base["metadata"]["verse_reference"],
                "source_text": base["source_text"],
                "reference_text": base["reference_text"],
                "pev_reference_text": base["metadata"]["pev_reference_text"],
                "pev_expansion_ratio": base["metadata"]["pev_expansion_ratio"],
                "outputs": {arm: group[arm]["translated_text"] for arm in ARMS},
                "chrf": {arm: group[arm]["metrics"]["chrf"] for arm in ARMS},
                "ter": {arm: group[arm]["metrics"]["ter"] for arm in ARMS},
                "output_words": {
                    arm: len(group[arm]["translated_text"].split()) for arm in ARMS
                },
                "foreign_letters": {
                    arm: _foreign_letters(group[arm]["translated_text"]) for arm in ARMS
                },
                "chrf_difference": treatment["metrics"]["chrf"]
                - base["metrics"]["chrf"],
                "ter_improvement": base["metrics"]["ter"]
                - treatment["metrics"]["ter"],
            }
        )
    differences = [row["chrf_difference"] for row in detail]
    ter_improvements = [row["ter_improvement"] for row in detail]
    chrf_ci = _bootstrap(differences, stable_seed(20260821, "moderate-pev", "chrf"))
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
        "chrf_difference_ci": chrf_ci,
        "positive_units": sum(value > 0 for value in differences),
        "mean_ter_improvement": float(np.mean(ter_improvements)),
        "ter_improvement_ci": _bootstrap(
            ter_improvements, stable_seed(20260821, "moderate-pev", "ter")
        ),
        "mean_output_word_change": float(
            np.mean(
                [
                    row["output_words"]["pev_paraphrase"] - row["output_words"]["gold_20"]
                    for row in detail
                ]
            )
        ),
        "foreign_script_units": {
            arm: sum(bool(row["foreign_letters"][arm]) for row in detail) for arm in ARMS
        },
        "mean_prompt_tokens": {
            arm: float(np.mean([row["completion"]["prompt_tokens"] for row in rows if row["arm"] == arm]))
            for arm in ARMS
        },
        "reported_cost": {
            arm: float(sum(row["completion"]["cost"] or 0 for row in rows if row["arm"] == arm))
            for arm in ARMS
        },
        "numeric_confirmation": (
            float(np.mean(differences)) >= 1.0
            and chrf_ci[0] > 0.0
            and sum(value > 0 for value in differences) >= 15
            and float(np.mean(ter_improvements)) >= 0.0
        ),
        "units_detail": detail,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
