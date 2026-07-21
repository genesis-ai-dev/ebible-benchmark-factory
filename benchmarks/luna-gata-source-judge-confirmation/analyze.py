#!/usr/bin/env python3
"""Evaluate frozen Gata' judge choices only after adjudication completes."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from ebiblebench.alignment import lexical_tokens
from ebiblebench.corpus import file_sha256
from ebiblebench.metrics import TranslationScorer
from ebiblebench.prompts import parse_tagged_output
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
    plan = yaml.safe_load((benchmark / "plan.yaml").read_text(encoding="utf-8"))
    parent = plan["candidate_parent"]
    parent_path = (benchmark / parent["trials_file"]).resolve()
    if file_sha256(parent_path) != parent["trials_sha256"]:
        raise ValueError("Frozen candidate parent changed")
    recovery_config = plan["format_recovery"]
    recovery_path = (benchmark / recovery_config["file"]).resolve()
    if file_sha256(recovery_path) != recovery_config["sha256"]:
        raise ValueError("Frozen format recovery changed")
    recovery = json.loads(recovery_path.read_text(encoding="utf-8"))

    parent_rows = [
        json.loads(line)
        for line in parent_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    candidates = defaultdict(dict)
    for row in parent_rows:
        if row["trial_id"] == recovery["trial_id"]:
            if hashlib.sha256(row["raw_output"].encode("utf-8")).hexdigest() != recovery["raw_output_sha256"]:
                raise ValueError("Recovered raw candidate changed")
            if parse_tagged_output(row["raw_output"]) != recovery["recovered_translation"]:
                raise ValueError("Parser recovery differs from frozen text")
            row["translated_text"] = recovery["recovered_translation"]
        candidates[row["unit_id"]][row["arm"]] = row
    judge_rows = [
        json.loads(line)
        for line in (run_dir / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(judge_rows) != 10 or any(row["completion"]["error"] for row in judge_rows):
        raise ValueError("Expected ten successful judge calls")

    scorer = TranslationScorer()
    units = []
    for judge in sorted(judge_rows, key=lambda row: row["unit_id"]):
        choice = judge["translated_text"].strip().upper()
        mapping = judge["metadata"]["label_to_candidate"]
        if choice not in mapping:
            raise ValueError(f"Invalid judge choice {choice!r} for {judge['unit_id']}")
        selected_number = int(mapping[choice])
        rows = [candidates[judge["unit_id"]][f"candidate_{number}"] for number in (1, 2, 3)]
        hypotheses = [row["translated_text"] for row in rows]
        reference = rows[0]["reference_text"]
        qualities = np.asarray(
            [scorer.sentence(hypothesis, reference)["chrf"] for hypothesis in hypotheses],
            dtype=float,
        )
        mean_candidate = float(qualities.mean())
        selected_index = selected_number - 1
        mbr_index = chrf_mbr_select(hypotheses).selected_index
        longest = max(
            range(3), key=lambda index: (len(lexical_tokens(hypotheses[index])), -index)
        )
        units.append(
            {
                "unit_id": judge["unit_id"],
                "verse_reference": rows[0]["metadata"]["verse_reference"],
                "source_text": rows[0]["source_text"],
                "reference_text": reference,
                "choice_label": choice,
                "label_to_candidate": mapping,
                "selected_candidate": selected_number,
                "selected_translation": hypotheses[selected_index],
                "candidate_translations": hypotheses,
                "candidate_chrf": qualities.tolist(),
                "selected_chrf": float(qualities[selected_index]),
                "expected_single_draw_chrf": mean_candidate,
                "selected_minus_expected_single_draw": float(qualities[selected_index] - mean_candidate),
                "selected_minus_candidate_1": float(qualities[selected_index] - qualities[0]),
                "oracle_candidate": int(np.argmax(qualities)) + 1,
                "mbr_candidate": mbr_index + 1,
                "longest_candidate": longest + 1,
            }
        )

    effects = np.asarray([unit["selected_minus_expected_single_draw"] for unit in units])
    candidate_one = np.asarray([unit["selected_minus_candidate_1"] for unit in units])
    judge_cost = sum(row["completion"]["cost"] or 0.0 for row in judge_rows)
    payload = {
        "status": "complete",
        "run_id": run_dir.name,
        "language": "Gata'",
        "gold_used_for_selection": False,
        "units": len(units),
        "expected_single_draw_mean_chrf": float(np.mean([unit["expected_single_draw_chrf"] for unit in units])),
        "mean_candidate_chrf_by_draw": [
            float(np.mean([unit["candidate_chrf"][index] for unit in units]))
            for index in range(3)
        ],
        "judge_selected_mean_chrf": float(np.mean([unit["selected_chrf"] for unit in units])),
        "judge_minus_expected_single_draw": float(effects.mean()),
        "judge_minus_expected_single_draw_ci": list(_interval(effects, 20260803)),
        "positive_units": int((effects > 0).sum()),
        "judge_minus_candidate_1": float(candidate_one.mean()),
        "judge_minus_candidate_1_ci": list(_interval(candidate_one, 20260804)),
        "oracle_matches": sum(unit["selected_candidate"] == unit["oracle_candidate"] for unit in units),
        "mbr_matches": sum(unit["selected_candidate"] == unit["mbr_candidate"] for unit in units),
        "longest_matches": sum(unit["selected_candidate"] == unit["longest_candidate"] for unit in units),
        "oracle_mean_chrf": float(
            np.mean(
                [max(unit["candidate_chrf"]) for unit in units]
            )
        ),
        "mbr_selected_mean_chrf": float(
            np.mean(
                [
                    unit["candidate_chrf"][unit["mbr_candidate"] - 1]
                    for unit in units
                ]
            )
        ),
        "longest_selected_mean_chrf": float(
            np.mean(
                [
                    unit["candidate_chrf"][unit["longest_candidate"] - 1]
                    for unit in units
                ]
            )
        ),
        "selected_candidate_counts": dict(Counter(unit["selected_candidate"] for unit in units)),
        "candidate_generation_reported_cost": float(parent["reported_cost_usd"]),
        "judge_reported_cost": judge_cost,
        "combined_workflow_cost": float(parent["reported_cost_usd"]) + judge_cost,
        "format_recoveries": 1,
        "units_detail": units,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
