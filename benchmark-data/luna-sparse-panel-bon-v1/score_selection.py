#!/usr/bin/env python3
"""Score gold-blind choices against the frozen sparse-panel 8-draw pool."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.selection import expected_best_of_n

EXTRACT = Path(__file__).resolve().parent
CANDIDATES = 8


def load_units() -> dict[str, dict]:
    rows = {}
    for line in (EXTRACT / "data" / "units.jsonl").read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        rows[row["unit_id"]] = row
    if len(rows) != 40:
        raise ValueError(f"Expected 40 frozen units; got {len(rows)}")
    return rows


def load_choices(path: Path) -> dict[str, int]:
    text = path.read_text(encoding="utf-8")
    payload = json.loads(text) if text.lstrip().startswith("{") else None
    if isinstance(payload, dict) and "unit_id" not in payload:
        return {key: int(value) for key, value in payload.items()}
    choices = {}
    for line in text.splitlines():
        if not line:
            continue
        row = json.loads(line)
        choices[row["unit_id"]] = int(row["selected_candidate"])
    return choices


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


def score_choices(choices: dict[str, int], seed: int = 20260828) -> dict:
    units = load_units()
    details = []
    for unit_id, unit in sorted(units.items()):
        scores = [float(candidate["chrf"]) for candidate in unit["candidates"]]
        selected = choices.get(unit_id)
        parse_failed = selected not in range(1, CANDIDATES + 1)
        selected_chrf = 0.0 if parse_failed else scores[selected - 1]
        mean_chrf = float(np.mean(scores))
        oracle = expected_best_of_n(scores, CANDIDATES)
        details.append(
            {
                "unit_id": unit_id,
                "language_code": unit["language_code"],
                "language_name": unit["language_name"],
                "parse_failed": parse_failed,
                "selected_candidate": 0 if parse_failed else selected,
                "selected_chrf": selected_chrf,
                "expected_single_draw_chrf": mean_chrf,
                "oracle_chrf": oracle,
                "gain": selected_chrf - mean_chrf,
                "oracle_gain": oracle - mean_chrf,
            }
        )
    by_language = defaultdict(list)
    for row in details:
        by_language[row["language_code"]].append(row)
    language_rows = []
    language_effects = {}
    for code, language_units in sorted(by_language.items()):
        effects = [row["gain"] for row in language_units]
        language_effects[code] = effects
        language_rows.append(
            {
                "language_code": code,
                "language_name": language_units[0]["language_name"],
                "gain": float(np.mean(effects)),
                "oracle_gain": float(np.mean([row["oracle_gain"] for row in language_units])),
                "parse_failures": sum(row["parse_failed"] for row in language_units),
            }
        )
    judge_gain = float(np.mean([row["gain"] for row in language_rows]))
    oracle_gain = float(np.mean([row["oracle_gain"] for row in language_rows]))
    interval = _language_blocked_interval(language_effects, seed)
    return {
        "units": len(details),
        "missing_or_invalid": sum(row["parse_failed"] for row in details),
        "judge_minus_expected_single_draw": judge_gain,
        "judge_minus_expected_single_draw_ci": list(interval),
        "oracle_minus_expected_single_draw": oracle_gain,
        "positive_languages": sum(row["gain"] > 0 for row in language_rows),
        "promising": judge_gain >= 1.0 and interval[0] > 0 and sum(row["gain"] > 0 for row in language_rows) >= 6,
        "languages_detail": language_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("choices", type=Path)
    args = parser.parse_args()
    print(json.dumps(score_choices(load_choices(args.choices.expanduser())), indent=2))


if __name__ == "__main__":
    main()
