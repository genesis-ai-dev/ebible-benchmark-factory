#!/usr/bin/env python3
"""Evaluate source-grounded choices against frozen candidate outcomes."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.alignment import lexical_tokens
from ebiblebench.corpus import file_sha256
from ebiblebench.selection import chrf_mbr_select


def _interval(values: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = values[
        rng.integers(0, len(values), size=(20_000, len(values)))
    ].mean(axis=1)
    return tuple(float(value) for value in np.quantile(draws, [0.025, 0.975]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("judge_run", type=Path)
    args = parser.parse_args()
    run_dir = args.judge_run.expanduser().resolve()
    benchmark = Path(__file__).parent
    plan = __import__("yaml").safe_load((benchmark / "plan.yaml").read_text())
    parent = plan["candidate_parent"]
    parent_path = (benchmark / parent["trials_file"]).resolve()
    if file_sha256(parent_path) != parent["trials_sha256"]:
        raise ValueError("Frozen candidate parent changed")
    parent_rows = [
        json.loads(line)
        for line in parent_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    candidates = defaultdict(dict)
    for row in parent_rows:
        candidates[row["unit_id"]][row["arm"]] = row
    judge_rows = [
        json.loads(line)
        for line in (run_dir / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(judge_rows) != 12 or any(row["completion"]["error"] for row in judge_rows):
        raise ValueError("Expected twelve successful judge calls")

    units = []
    for judge in sorted(judge_rows, key=lambda row: row["unit_id"]):
        choice = judge["translated_text"].strip().upper()
        mapping = judge["metadata"]["label_to_candidate"]
        if choice not in mapping:
            raise ValueError(f"Invalid judge choice {choice!r} for {judge['unit_id']}")
        selected_number = int(mapping[choice])
        rows = [candidates[judge["unit_id"]][f"candidate_{number}"] for number in (1, 2, 3)]
        qualities = np.asarray([row["metrics"]["chrf"] for row in rows], dtype=float)
        hypotheses = [row["translated_text"] for row in rows]
        mean_candidate = float(qualities.mean())
        mbr_index = chrf_mbr_select(hypotheses).selected_index
        longest = max(
            range(3), key=lambda index: (len(lexical_tokens(hypotheses[index])), -index)
        )
        selected_index = selected_number - 1
        units.append(
            {
                "unit_id": judge["unit_id"],
                "verse_reference": rows[0]["metadata"]["verse_reference"],
                "source_text": rows[0]["source_text"],
                "reference_text": rows[0]["reference_text"],
                "choice_label": choice,
                "label_to_candidate": mapping,
                "selected_candidate": selected_number,
                "selected_translation": hypotheses[selected_index],
                "candidate_chrf": qualities.tolist(),
                "selected_chrf": float(qualities[selected_index]),
                "expected_single_draw_chrf": mean_candidate,
                "selected_minus_expected_single_draw": float(
                    qualities[selected_index] - mean_candidate
                ),
                "selected_minus_candidate_1": float(
                    qualities[selected_index] - qualities[0]
                ),
                "oracle_candidate": int(np.argmax(qualities)) + 1,
                "mbr_candidate": mbr_index + 1,
                "longest_candidate": longest + 1,
            }
        )
    effects = np.asarray([unit["selected_minus_expected_single_draw"] for unit in units])
    candidate_one_effects = np.asarray(
        [unit["selected_minus_candidate_1"] for unit in units]
    )
    total_judge_cost = sum(row["completion"]["cost"] or 0.0 for row in judge_rows)
    payload = {
        "status": "complete",
        "run_id": run_dir.name,
        "gold_used_for_selection": False,
        "units": len(units),
        "expected_single_draw_mean_chrf": float(
            np.mean([unit["expected_single_draw_chrf"] for unit in units])
        ),
        "judge_selected_mean_chrf": float(np.mean([unit["selected_chrf"] for unit in units])),
        "judge_minus_expected_single_draw": float(effects.mean()),
        "judge_minus_expected_single_draw_ci": list(_interval(effects, 20260730)),
        "positive_units": int((effects > 0).sum()),
        "judge_minus_candidate_1": float(candidate_one_effects.mean()),
        "judge_minus_candidate_1_ci": list(
            _interval(candidate_one_effects, 20260731)
        ),
        "oracle_matches": sum(
            unit["selected_candidate"] == unit["oracle_candidate"] for unit in units
        ),
        "mbr_matches": sum(
            unit["selected_candidate"] == unit["mbr_candidate"] for unit in units
        ),
        "longest_matches": sum(
            unit["selected_candidate"] == unit["longest_candidate"] for unit in units
        ),
        "selected_candidate_counts": dict(Counter(unit["selected_candidate"] for unit in units)),
        "judge_reported_cost": total_judge_cost,
        "candidate_generation_reported_cost": float(parent["reported_cost_usd"]),
        "combined_workflow_cost": total_judge_cost + float(parent["reported_cost_usd"]),
        "units_detail": units,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
