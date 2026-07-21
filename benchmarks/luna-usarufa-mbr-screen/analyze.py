#!/usr/bin/env python3
"""Audit the post-hoc three-draw Usarufa chrF-MBR discovery screen."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ebiblebench.alignment import lexical_tokens
from ebiblebench.corpus import file_sha256
from ebiblebench.selection import chrf_mbr_select


ROOT = Path(__file__).resolve().parents[2]
INPUTS = (
    (
        ROOT / "benchmark_results/20260721T172850Z-luna-usarufa-coverage-gated-aids-f16a1d46/trials.jsonl",
        "87c69cdeeb92ee67ff82e001a78306faafaaaf920f1d8708df4202f97fbebb4b",
    ),
    (
        ROOT / "benchmark_results/20260721T182116Z-luna-usarufa-grammar-guide-confirmation-52d1c424/trials.jsonl",
        "b2e27fa7fb0a122529f1417a750e7b3b46fe73a47d4d5c14f88bd47e863ab2e4",
    ),
    (
        ROOT / "benchmark_results/20260721T182549Z-luna-usarufa-semantic-scaffold-confirmation-bcdefe16/trials.jsonl",
        "be9740a76b915b88059c7b8d381b6836ffb450c6fd45b4748523a111a63961df",
    ),
)


def _baseline_rows(path: Path, expected_hash: str) -> dict[str, dict]:
    if file_sha256(path) != expected_hash:
        raise ValueError(f"Frozen discovery input changed: {path}")
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    selected = {row["unit_id"]: row for row in rows if row["arm"] == "baseline"}
    if len(selected) != 10 or any(row["completion"]["error"] for row in selected.values()):
        raise ValueError("Each input must contain ten successful baseline rows")
    return selected


def _interval(differences: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(20260725)
    draws = differences[
        rng.integers(0, len(differences), size=(20_000, len(differences)))
    ].mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def main() -> None:
    runs = [_baseline_rows(path, digest) for path, digest in INPUTS]
    units = sorted(set.intersection(*(set(rows) for rows in runs)))
    if len(units) != 10:
        raise ValueError("Discovery runs do not share exactly ten units")

    unit_rows = []
    for unit in units:
        rows = [run[unit] for run in runs]
        if len({row["prompt_hash"] for row in rows}) != 1:
            raise ValueError(f"Prompt changed across draws for {unit}")
        if any(
            row["model"] != "openai/gpt-5.6-luna"
            or row["reasoning_effort"] != "none"
            or row["completion"]["actual_model"] != "openai/gpt-5.6-luna"
            or row["completion"]["reasoning_tokens"] != 0
            for row in rows
        ):
            raise ValueError(f"Model settings changed across draws for {unit}")
        hypotheses = [row["translated_text"] for row in rows]
        qualities = np.asarray([row["metrics"]["chrf"] for row in rows], dtype=float)
        selection = chrf_mbr_select(hypotheses)
        longest = max(
            range(3), key=lambda index: (len(lexical_tokens(hypotheses[index])), -index)
        )
        oracle = int(np.argmax(qualities))
        expected_single = float(qualities.mean())
        unit_rows.append(
            {
                "unit_id": unit,
                "verse_reference": rows[0]["metadata"]["verse_reference"],
                "candidate_chrf": qualities.tolist(),
                "mbr_scores": list(selection.scores),
                "mbr_selected_candidate": selection.selected_index + 1,
                "longest_candidate": longest + 1,
                "oracle_candidate": oracle + 1,
                "expected_single_draw_chrf": expected_single,
                "mbr_chrf": float(qualities[selection.selected_index]),
                "longest_chrf": float(qualities[longest]),
                "oracle_chrf": float(qualities[oracle]),
            }
        )

    mbr_differences = np.asarray(
        [row["mbr_chrf"] - row["expected_single_draw_chrf"] for row in unit_rows]
    )
    longest_differences = np.asarray(
        [row["longest_chrf"] - row["expected_single_draw_chrf"] for row in unit_rows]
    )
    low, high = _interval(mbr_differences)
    payload = {
        "status": "passed",
        "design": "post_hoc_discovery_screen_from_three_preexisting_identical_prompt_draws",
        "gold_used_for_selection": False,
        "paired_units": len(units),
        "candidate_calls": 3 * len(units),
        "mean_candidate_chrf_by_draw": [
            float(np.mean([row["candidate_chrf"][index] for row in unit_rows]))
            for index in range(3)
        ],
        "expected_single_draw_mean_chrf": float(
            np.mean([row["expected_single_draw_chrf"] for row in unit_rows])
        ),
        "mbr_mean_chrf": float(np.mean([row["mbr_chrf"] for row in unit_rows])),
        "mbr_minus_expected_single_draw": float(mbr_differences.mean()),
        "mbr_bootstrap_ci": [low, high],
        "mbr_positive_units": int((mbr_differences > 0).sum()),
        "mbr_oracle_matches": sum(
            row["mbr_selected_candidate"] == row["oracle_candidate"] for row in unit_rows
        ),
        "longest_minus_expected_single_draw": float(longest_differences.mean()),
        "oracle_mean_chrf": float(np.mean([row["oracle_chrf"] for row in unit_rows])),
        "input_sha256": [digest for _, digest in INPUTS],
        "units": unit_rows,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
