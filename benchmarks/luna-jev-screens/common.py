"""Load and score frozen Jev screen slices."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from questions import SCREENS

EXTRACT = Path(__file__).resolve().parents[2] / "benchmark-data" / "jev-screens-v1"


def load_units(screen: str) -> dict[str, dict]:
    rows = {}
    path = EXTRACT / "data" / f"{screen}.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        rows[row["unit_id"]] = row
    expected = {"wrong_language": 64, "example_gate": 120, "paraphrase": 80, "entity": 64}
    if len(rows) != expected[screen]:
        raise ValueError(f"{screen}: expected {expected[screen]} units, got {len(rows)}")
    return rows


def _kind_accuracy(rows: list[dict], kind: str) -> float:
    group = [row for row in rows if row["break_type"] == kind]
    if not group:
        return 0.0
    return sum(row["correct"] for row in group) / len(group)


def _fitness(rows: list[dict], kinds: tuple[str, ...]) -> float:
    return float(np.mean([_kind_accuracy(rows, kind) for kind in kinds]))


def _interval(by_language: dict[str, list[dict]], kinds: tuple[str, ...], seed: int) -> tuple[float, float]:
    languages = list(by_language)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(20_000):
        sampled = rng.choice(languages, size=len(languages), replace=True)
        means = []
        for code in sampled:
            values = by_language[code]
            index = rng.integers(0, len(values), size=len(values))
            means.append(_fitness([values[i] for i in index], kinds))
        draws.append(float(np.mean(means)))
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def score_flags(screen: str, flags: dict[str, bool], seed: int = 20260917) -> dict:
    spec = SCREENS[screen]
    units = load_units(screen)
    details = []
    for unit_id, unit in sorted(units.items()):
        pred = flags.get(unit_id)
        missing = pred is None
        label = bool(unit[spec["label"]])
        guess = False if missing else bool(pred)
        details.append(
            {
                "unit_id": unit_id,
                "language_code": unit["language_code"],
                "language_name": unit["language_name"],
                "break_type": unit["break_type"],
                "label": label,
                "pred": guess,
                "missing": missing,
                "correct": (not missing) and guess == label,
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
                "fitness": _fitness(language_units, spec["kinds"]),
                "by_kind": {kind: _kind_accuracy(language_units, kind) for kind in spec["kinds"]},
                "missing": sum(row["missing"] for row in language_units),
            }
        )
    kinds = {
        kind: float(np.mean([row["by_kind"][kind] for row in language_rows]))
        for kind in spec["kinds"]
    }
    fitness = float(np.mean([row["fitness"] for row in language_rows]))
    clean_kind = spec["kinds"][0]
    positive = float(np.mean([kinds[kind] for kind in spec["positive_kinds"]]))
    if screen == "example_gate":
        clean = kinds["keep"]
        positive = float(np.mean([kinds["mismatch"], kinds["wrong_language"]]))
    elif screen == "wrong_language":
        clean = 1.0 - (1.0 - kinds["human"])
        # human accuracy is leave-alone; positive is catch rate on swaps
        clean = kinds["human"]
        positive = kinds["wrong_language"]
    elif screen == "paraphrase":
        clean = kinds["farthest"]
        positive = kinds["closest"]
    else:
        clean = kinds["human"]
        positive = kinds["name_number"]
    interval = _interval(by_language, spec["kinds"], seed)
    return {
        "units": len(details),
        "missing_or_invalid": sum(row["missing"] for row in details),
        "fitness": fitness,
        "fitness_ci": list(interval),
        "by_kind": kinds,
        "clean_accuracy": clean,
        "positive_accuracy": positive,
        "languages_detail": language_rows,
        "promising": clean >= spec["promising_clean"] and positive >= spec["promising_positive"],
    }
