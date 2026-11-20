#!/usr/bin/env python3
"""Language-weighted wreck-detection score for the frozen anomaly slice."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

EXTRACT = Path(__file__).resolve().parent
KINDS = ("human", "omit", "char_edit", "wrong_language")


def load_units() -> dict[str, dict]:
    rows = {}
    for line in (EXTRACT / "data" / "units.jsonl").read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        rows[row["unit_id"]] = row
    if len(rows) != 128:
        raise ValueError(f"Expected 128 frozen units; got {len(rows)}")
    return rows


def _kind_accuracy(rows: list[dict], kind: str, field: str) -> float:
    group = [row for row in rows if row["break_type"] == kind]
    if not group:
        return 0.0
    hits = 0
    for row in group:
        flagged = bool(row[field])
        hits += flagged == bool(row["should_flag"])
    return hits / len(group)


def _fitness(rows: list[dict], field: str) -> float:
    return float(np.mean([_kind_accuracy(rows, kind, field) for kind in KINDS]))


def _language_blocked_interval(
    by_language: dict[str, list[dict]],
    field: str,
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
            values = by_language[code]
            index = rng.integers(0, len(values), size=len(values))
            means.append(_fitness([values[i] for i in index], field))
        draws.append(float(np.mean(means)))
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def score_flags(flags: dict[str, bool], field_name: str = "flag", seed: int = 20260917) -> dict:
    units = load_units()
    details = []
    for unit_id, unit in sorted(units.items()):
        flagged = flags.get(unit_id)
        missing = flagged is None
        pred = False if missing else bool(flagged)
        details.append(
            {
                "unit_id": unit_id,
                "language_code": unit["language_code"],
                "language_name": unit["language_name"],
                "break_type": unit["break_type"],
                "should_flag": unit["should_flag"],
                field_name: pred,
                "missing": missing,
                "correct": (not missing) and pred == unit["should_flag"],
            }
        )
    by_language: dict[str, list[dict]] = defaultdict(list)
    for row in details:
        by_language[row["language_code"]].append(row)
    language_rows = []
    for code, language_units in sorted(by_language.items()):
        language_rows.append(
            {
                "language_code": code,
                "language_name": language_units[0]["language_name"],
                "fitness": _fitness(language_units, field_name),
                "by_kind": {
                    kind: _kind_accuracy(language_units, kind, field_name) for kind in KINDS
                },
                "missing": sum(row["missing"] for row in language_units),
            }
        )
    fitness = float(np.mean([row["fitness"] for row in language_rows]))
    interval = _language_blocked_interval(by_language, field_name, seed)
    kind_lw = {
        kind: float(np.mean([row["by_kind"][kind] for row in language_rows])) for kind in KINDS
    }
    return {
        "units": len(details),
        "missing_or_invalid": sum(row["missing"] for row in details),
        "fitness": fitness,
        "fitness_ci": list(interval),
        "by_kind": kind_lw,
        "clean_accuracy": kind_lw["human"],
        "wreck_tpr": float(np.mean([kind_lw[kind] for kind in KINDS if kind != "human"])),
        "languages_detail": language_rows,
        "promising": fitness >= 0.80 and kind_lw["human"] >= 0.90,
    }


def l0003_flags(units: dict[str, dict] | None = None) -> dict[str, bool]:
    units = units or load_units()
    return {unit_id: bool(unit["l0003_flag"]) for unit_id, unit in units.items()}
