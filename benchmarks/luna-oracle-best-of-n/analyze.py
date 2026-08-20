#!/usr/bin/env python3
"""Oracle Best-of-N curve from a completed eight-draw run."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.selection import expected_best_of_n

N_VALUES = (1, 2, 3, 4, 8)
PRIMARY_N = 8


def _language_blocked_interval(
    by_language: dict[str, list[float]],
    seed: int,
    samples: int = 20_000,
) -> tuple[float, float]:
    languages = list(by_language)
    verse_counts = {code: len(values) for code, values in by_language.items()}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        sampled = rng.choice(languages, size=len(languages), replace=True)
        means = []
        for code in sampled:
            values = np.asarray(by_language[code], dtype=float)
            index = rng.integers(0, verse_counts[code], size=verse_counts[code])
            means.append(float(values[index].mean()))
        draws.append(float(np.mean(means)))
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    rows = [
        json.loads(line)
        for line in (run_dir / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    by_unit = defaultdict(dict)
    for row in rows:
        by_unit[row["unit_id"]][row["arm"]] = row
    expected_arms = {f"candidate_{number}" for number in range(1, 9)}
    if any(set(unit) != expected_arms for unit in by_unit.values()):
        raise ValueError("Each unit must contain eight candidate arms")

    units = []
    for unit_id in sorted(by_unit):
        candidates = [
            by_unit[unit_id][f"candidate_{number}"] for number in range(1, 9)
        ]
        scores = [
            float(row["metrics"]["chrf"])
            if not row["completion"]["error"]
            else 0.0
            for row in candidates
        ]
        texts = [row["translated_text"] for row in candidates]
        first = candidates[0]
        oracle = {n: expected_best_of_n(scores, n) for n in N_VALUES}
        units.append(
            {
                "unit_id": unit_id,
                "language_code": first["metadata"]["language_code"],
                "language_name": first["metadata"]["language_name"],
                "verse_reference": first["metadata"]["verse_reference"],
                "shared_verse_slot": first["metadata"]["shared_verse_slot"],
                "candidate_chrf": scores,
                "unique_translations": len({text.strip() for text in texts}),
                "failed_candidates": sum(
                    1 for row in candidates if row["completion"]["error"]
                ),
                "oracle": oracle,
                "gain": {n: oracle[n] - oracle[1] for n in N_VALUES},
            }
        )

    by_language = defaultdict(list)
    for unit in units:
        by_language[unit["language_code"]].append(unit)

    language_rows = []
    for code, language_units in sorted(by_language.items()):
        gains = {
            n: float(np.mean([unit["gain"][n] for unit in language_units]))
            for n in N_VALUES
        }
        language_rows.append(
            {
                "language_code": code,
                "language_name": language_units[0]["language_name"],
                "units": len(language_units),
                "expected_single_draw": float(
                    np.mean([unit["oracle"][1] for unit in language_units])
                ),
                "oracle": {
                    n: float(np.mean([unit["oracle"][n] for unit in language_units]))
                    for n in N_VALUES
                },
                "gain": gains,
                "mean_unique_translations": float(
                    np.mean([unit["unique_translations"] for unit in language_units])
                ),
            }
        )

    language_gains = {
        n: {row["language_code"]: row["gain"][n] for row in language_rows}
        for n in N_VALUES
    }
    weighted = {
        n: float(np.mean(list(language_gains[n].values()))) for n in N_VALUES
    }
    verse_gains = {
        code: [unit["gain"][PRIMARY_N] for unit in language_units]
        for code, language_units in by_language.items()
    }
    primary_ci = _language_blocked_interval(verse_gains, 20260819)
    positive_languages = sum(
        1 for row in language_rows if row["gain"][PRIMARY_N] > 0
    )
    payload = {
        "status": "complete",
        "run_id": run_dir.name,
        "gold_used_for_selection": True,
        "paired_units": len(units),
        "languages": len(language_rows),
        "candidate_calls": len(rows),
        "failed_calls": sum(unit["failed_candidates"] for unit in units),
        "n_values": list(N_VALUES),
        "language_weighted_gain": weighted,
        "oracle_8_minus_single_draw": weighted[PRIMARY_N],
        "oracle_8_minus_single_draw_ci": list(primary_ci),
        "positive_languages_at_8": positive_languages,
        "increment_4_minus_2": weighted[4] - weighted[2],
        "increment_8_minus_4": weighted[PRIMARY_N] - weighted[4],
        "promising": (
            weighted[PRIMARY_N] >= 1.0
            and primary_ci[0] > 0
            and positive_languages >= 6
        ),
        "total_reported_cost": sum(
            row["completion"]["cost"] or 0.0 for row in rows
        ),
        "languages_detail": language_rows,
        "units": units,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
