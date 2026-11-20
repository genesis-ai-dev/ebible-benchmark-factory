#!/usr/bin/env python3
"""Score gold-blind judge choices against the frozen eight-candidate pool."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.alignment import lexical_tokens
from ebiblebench.corpus import file_sha256
from ebiblebench.selection import chrf_mbr_select, expected_best_of_n


def _language_blocked_interval(
    by_language: dict[str, list[float]],
    seed: int,
    samples: int = 20_000,
) -> tuple[float, float]:
    languages = list(by_language)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        sampled = rng.choice(languages, size=len(languages), replace=True)
        means = []
        for code in sampled:
            values = np.asarray(by_language[code], dtype=float)
            index = rng.integers(0, len(values), size=len(values))
            means.append(float(values[index].mean()))
        draws.append(float(np.mean(means)))
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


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
    if {row["unit_id"] for row in judge_rows} != set(candidates):
        raise ValueError("Judge run units do not match the frozen candidate pool")

    units = []
    for judge in sorted(judge_rows, key=lambda row: row["unit_id"]):
        rows = [
            candidates[judge["unit_id"]][f"candidate_{number}"]
            for number in range(1, 9)
        ]
        qualities = np.asarray(
            [
                float(row["metrics"]["chrf"]) if not row["completion"]["error"] else 0.0
                for row in rows
            ],
            dtype=float,
        )
        ters = np.asarray(
            [
                float(row["metrics"]["ter"]) if not row["completion"]["error"] else 100.0
                for row in rows
            ],
            dtype=float,
        )
        hypotheses = [row["translated_text"] for row in rows]
        mapping = judge["metadata"]["label_to_candidate"]
        raw_choice = "" if judge["completion"]["error"] else judge["translated_text"]
        choice = raw_choice.strip().upper()
        parse_failed = bool(judge["completion"]["error"]) or choice not in mapping
        selected_number = 0 if parse_failed else int(mapping[choice])
        selected_index = selected_number - 1
        selected_chrf = 0.0 if parse_failed else float(qualities[selected_index])
        selected_ter = 100.0 if parse_failed else float(ters[selected_index])
        mean_candidate = float(qualities.mean())
        oracle = expected_best_of_n(qualities.tolist(), 8)
        mbr_index = chrf_mbr_select(hypotheses).selected_index
        longest = max(
            range(8), key=lambda index: (len(lexical_tokens(hypotheses[index])), -index)
        )
        units.append(
            {
                "unit_id": judge["unit_id"],
                "language_code": rows[0]["metadata"]["language_code"],
                "language_name": rows[0]["metadata"]["language_name"],
                "verse_reference": rows[0]["metadata"]["verse_reference"],
                "choice_label": None if parse_failed else choice,
                "parse_failed": parse_failed,
                "selected_candidate": selected_number,
                "selected_chrf": selected_chrf,
                "expected_single_draw_chrf": mean_candidate,
                "selected_minus_expected_single_draw": selected_chrf - mean_candidate,
                "selected_minus_candidate_1": selected_chrf - float(qualities[0]),
                "oracle_chrf": oracle,
                "oracle_minus_expected_single_draw": oracle - mean_candidate,
                "selected_ter": selected_ter,
                "expected_single_draw_ter": float(ters.mean()),
                "oracle_candidate": int(np.argmax(qualities)) + 1,
                "mbr_candidate": mbr_index + 1,
                "longest_candidate": longest + 1,
            }
        )

    by_language = defaultdict(list)
    for unit in units:
        by_language[unit["language_code"]].append(unit)

    language_rows = []
    language_effects = {}
    for code, language_units in sorted(by_language.items()):
        effects = [unit["selected_minus_expected_single_draw"] for unit in language_units]
        language_effects[code] = effects
        language_rows.append(
            {
                "language_code": code,
                "language_name": language_units[0]["language_name"],
                "units": len(language_units),
                "expected_single_draw": float(
                    np.mean([unit["expected_single_draw_chrf"] for unit in language_units])
                ),
                "judge": float(np.mean([unit["selected_chrf"] for unit in language_units])),
                "oracle": float(np.mean([unit["oracle_chrf"] for unit in language_units])),
                "gain": float(np.mean(effects)),
                "oracle_gain": float(
                    np.mean(
                        [unit["oracle_minus_expected_single_draw"] for unit in language_units]
                    )
                ),
                "parse_failures": sum(unit["parse_failed"] for unit in language_units),
            }
        )

    judge_gain = float(np.mean([row["gain"] for row in language_rows]))
    oracle_gain = float(np.mean([row["oracle_gain"] for row in language_rows]))
    interval = _language_blocked_interval(language_effects, int(plan["inference"]["seed"]))
    ter_delta = float(
        np.mean([unit["selected_ter"] - unit["expected_single_draw_ter"] for unit in units])
    )
    payload = {
        "status": "complete",
        "run_id": run_dir.name,
        "gold_used_for_selection": False,
        "paired_units": len(units),
        "languages": len(language_rows),
        "judge_calls": len(judge_rows),
        "parse_failures": sum(unit["parse_failed"] for unit in units),
        "expected_single_draw_mean_chrf": float(
            np.mean([row["expected_single_draw"] for row in language_rows])
        ),
        "judge_selected_mean_chrf": float(np.mean([row["judge"] for row in language_rows])),
        "oracle_mean_chrf": float(np.mean([row["oracle"] for row in language_rows])),
        "judge_minus_expected_single_draw": judge_gain,
        "judge_minus_expected_single_draw_ci": list(interval),
        "oracle_minus_expected_single_draw": oracle_gain,
        "ceiling_fraction_recovered": (
            None if oracle_gain == 0 else judge_gain / oracle_gain
        ),
        "positive_languages": sum(row["gain"] > 0 for row in language_rows),
        "judge_minus_candidate_1": float(
            np.mean([unit["selected_minus_candidate_1"] for unit in units])
        ),
        "selected_minus_expected_ter": ter_delta,
        "oracle_matches": sum(
            unit["selected_candidate"] == unit["oracle_candidate"]
            for unit in units
            if not unit["parse_failed"]
        ),
        "mbr_matches": sum(
            unit["selected_candidate"] == unit["mbr_candidate"]
            for unit in units
            if not unit["parse_failed"]
        ),
        "longest_matches": sum(
            unit["selected_candidate"] == unit["longest_candidate"]
            for unit in units
            if not unit["parse_failed"]
        ),
        "selected_candidate_counts": dict(
            Counter(unit["selected_candidate"] for unit in units if not unit["parse_failed"])
        ),
        "promising": (
            judge_gain >= 1.0
            and interval[0] > 0
            and sum(row["gain"] > 0 for row in language_rows) >= 6
        ),
        "judge_reported_cost": sum(
            row["completion"]["cost"] or 0.0 for row in judge_rows
        ),
        "candidate_generation_reported_cost": float(parent["reported_cost_usd"]),
        "languages_detail": language_rows,
        "units_detail": units,
    }
    (run_dir / "analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
