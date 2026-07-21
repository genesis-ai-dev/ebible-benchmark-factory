#!/usr/bin/env python3
"""Reference-free selection and gold evaluation for a completed MBR run."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.alignment import lexical_tokens
from ebiblebench.selection import chrf_mbr_select


def _interval(values: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = values[
        rng.integers(0, len(values), size=(20_000, len(values)))
    ].mean(axis=1)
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
    expected = {"candidate_1", "candidate_2", "candidate_3"}
    if len(by_unit) != 12 or any(set(unit) != expected for unit in by_unit.values()):
        raise ValueError("Run must contain twelve complete three-candidate units")
    if any(row["completion"]["error"] for row in rows):
        raise ValueError("This frozen analysis requires three successful candidates per unit")

    units = []
    for unit_id in sorted(by_unit):
        candidates = [by_unit[unit_id][f"candidate_{number}"] for number in (1, 2, 3)]
        hypotheses = [candidate["translated_text"] for candidate in candidates]
        qualities = np.asarray(
            [candidate["metrics"]["chrf"] for candidate in candidates], dtype=float
        )
        selection = chrf_mbr_select(hypotheses)
        longest = max(
            range(3), key=lambda index: (len(lexical_tokens(hypotheses[index])), -index)
        )
        oracle = int(np.argmax(qualities))
        mean_candidate = float(qualities.mean())
        units.append(
            {
                "unit_id": unit_id,
                "verse_reference": candidates[0]["metadata"]["verse_reference"],
                "source_text": candidates[0]["source_text"],
                "reference_text": candidates[0]["reference_text"],
                "candidate_chrf": qualities.tolist(),
                "candidate_translations": hypotheses,
                "mbr_scores": list(selection.scores),
                "mbr_selected_candidate": selection.selected_index + 1,
                "mbr_translation": hypotheses[selection.selected_index],
                "mbr_chrf": float(qualities[selection.selected_index]),
                "expected_single_draw_chrf": mean_candidate,
                "mbr_minus_expected_single_draw": float(
                    qualities[selection.selected_index] - mean_candidate
                ),
                "mbr_minus_candidate_1": float(
                    qualities[selection.selected_index] - qualities[0]
                ),
                "longest_candidate": longest + 1,
                "longest_chrf": float(qualities[longest]),
                "oracle_candidate": oracle + 1,
                "oracle_chrf": float(qualities[oracle]),
            }
        )

    primary = np.asarray([unit["mbr_minus_expected_single_draw"] for unit in units])
    candidate_one = np.asarray([unit["mbr_minus_candidate_1"] for unit in units])
    longest = np.asarray(
        [unit["longest_chrf"] - unit["expected_single_draw_chrf"] for unit in units]
    )
    primary_ci = _interval(primary, 20260727)
    candidate_one_ci = _interval(candidate_one, 20260728)
    total_cost = sum(row["completion"]["cost"] or 0.0 for row in rows)
    payload = {
        "status": "complete",
        "run_id": run_dir.name,
        "gold_used_for_selection": False,
        "paired_units": len(units),
        "candidate_calls": len(rows),
        "failures": 0,
        "mean_candidate_chrf_by_draw": [
            float(np.mean([unit["candidate_chrf"][index] for unit in units]))
            for index in range(3)
        ],
        "expected_single_draw_mean_chrf": float(
            np.mean([unit["expected_single_draw_chrf"] for unit in units])
        ),
        "mbr_mean_chrf": float(np.mean([unit["mbr_chrf"] for unit in units])),
        "mbr_minus_expected_single_draw": float(primary.mean()),
        "mbr_minus_expected_single_draw_ci": list(primary_ci),
        "mbr_positive_units": int((primary > 0).sum()),
        "mbr_minus_candidate_1": float(candidate_one.mean()),
        "mbr_minus_candidate_1_ci": list(candidate_one_ci),
        "mbr_oracle_matches": sum(
            unit["mbr_selected_candidate"] == unit["oracle_candidate"] for unit in units
        ),
        "longest_minus_expected_single_draw": float(longest.mean()),
        "oracle_mean_chrf": float(np.mean([unit["oracle_chrf"] for unit in units])),
        "selected_candidate_counts": dict(
            Counter(unit["mbr_selected_candidate"] for unit in units)
        ),
        "total_reported_cost": total_cost,
        "expected_single_call_cost": total_cost / 3,
        "cost_multiplier": 3.0,
        "units": units,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
