#!/usr/bin/env python3
"""Apply the frozen character LM and evaluate its fresh candidate choices."""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.alignment import lexical_tokens
from ebiblebench.experiment import load_experiment
from ebiblebench.selection import CharNgramLanguageModel


def _interval(values: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = values[
        rng.integers(0, len(values), size=(20_000, len(values)))
    ].mean(axis=1)
    return tuple(float(value) for value in np.quantile(draws, [0.025, 0.975]))


def _foreign_letter(text: str) -> bool:
    return any(
        unicodedata.category(character).startswith("L")
        and "LATIN" not in unicodedata.name(character, "UNKNOWN")
        for character in text
    )


def _placeholder_reference(text: str) -> bool:
    """Recognize the literal missing-data marker found in this corpus."""

    return text.casefold().strip().startswith("missing?")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    benchmark = Path(__file__).parent.resolve()
    _, context, _ = load_experiment(benchmark)
    plan = context.plan.data
    selector = plan["selection"]
    language_model = CharNgramLanguageModel.fit(
        (context.corpus.target_lines[index] for index in context.approved_pool),
        order=int(selector["order"]),
        alpha=float(selector["alpha"]),
    )
    rows = [
        json.loads(line)
        for line in (run_dir / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(rows) != 36 or any(row["completion"]["error"] for row in rows):
        raise ValueError("Frozen analysis requires 36 successful candidate calls")
    by_unit = defaultdict(dict)
    for row in rows:
        by_unit[row["unit_id"]][row["arm"]] = row
    expected = {"candidate_1", "candidate_2", "candidate_3"}
    if len(by_unit) != 12 or any(set(group) != expected for group in by_unit.values()):
        raise ValueError("Run must contain twelve complete candidate trios")

    units = []
    for unit_id, group in sorted(by_unit.items()):
        candidates = [group[f"candidate_{number}"] for number in (1, 2, 3)]
        hypotheses = [candidate["translated_text"] for candidate in candidates]
        selection = language_model.select(hypotheses)
        chrf = np.asarray([candidate["metrics"]["chrf"] for candidate in candidates])
        ter = np.asarray([candidate["metrics"]["ter"] for candidate in candidates])
        selected = selection.selected_index
        longest = max(
            range(3), key=lambda index: (len(lexical_tokens(hypotheses[index])), -index)
        )
        oracle = int(np.argmax(chrf))
        token_repetitions = [
            max(Counter(lexical_tokens(hypothesis)).values(), default=0)
            for hypothesis in hypotheses
        ]
        units.append(
            {
                "unit_id": unit_id,
                "verse_reference": candidates[0]["metadata"]["verse_reference"],
                "source_text": candidates[0]["source_text"],
                "reference_text": candidates[0]["reference_text"],
                "placeholder_reference": _placeholder_reference(
                    candidates[0]["reference_text"]
                ),
                "candidate_translations": hypotheses,
                "candidate_chrf": chrf.tolist(),
                "candidate_ter": ter.tolist(),
                "charlm_scores": list(selection.scores),
                "selected_candidate": selected + 1,
                "selected_translation": hypotheses[selected],
                "selected_chrf": float(chrf[selected]),
                "expected_single_draw_chrf": float(chrf.mean()),
                "selected_minus_expected_chrf": float(chrf[selected] - chrf.mean()),
                "selected_ter": float(ter[selected]),
                "expected_single_draw_ter": float(ter.mean()),
                "ter_improvement": float(ter.mean() - ter[selected]),
                "selected_foreign_script": _foreign_letter(hypotheses[selected]),
                "selected_max_token_repetition": token_repetitions[selected],
                "longest_candidate": longest + 1,
                "oracle_candidate": oracle + 1,
            }
        )

    effects = np.asarray([unit["selected_minus_expected_chrf"] for unit in units])
    ter_improvements = np.asarray([unit["ter_improvement"] for unit in units])
    longest_matches = sum(
        unit["selected_candidate"] == unit["longest_candidate"] for unit in units
    )
    usable_units = [unit for unit in units if not unit["placeholder_reference"]]
    usable_effects = np.asarray(
        [unit["selected_minus_expected_chrf"] for unit in usable_units]
    )
    usable_ter = np.asarray([unit["ter_improvement"] for unit in usable_units])
    result = {
        "status": "complete",
        "run_id": run_dir.name,
        "language": "Usarufa",
        "selector_training_rows": len(context.approved_pool),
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
        "selected_mean_chrf": float(np.mean([unit["selected_chrf"] for unit in units])),
        "selected_minus_expected_chrf": float(effects.mean()),
        "selected_minus_expected_chrf_ci": list(_interval(effects, 20260826)),
        "positive_units": int((effects > 0).sum()),
        "expected_single_draw_mean_ter": float(
            np.mean([unit["expected_single_draw_ter"] for unit in units])
        ),
        "selected_mean_ter": float(np.mean([unit["selected_ter"] for unit in units])),
        "mean_ter_improvement": float(ter_improvements.mean()),
        "ter_improvement_ci": list(_interval(ter_improvements, 20260827)),
        "longest_matches": longest_matches,
        "oracle_matches": sum(
            unit["selected_candidate"] == unit["oracle_candidate"] for unit in units
        ),
        "selected_candidate_counts": dict(Counter(unit["selected_candidate"] for unit in units)),
        "selected_foreign_script_units": sum(unit["selected_foreign_script"] for unit in units),
        "selected_units_with_token_repeated_four_times": sum(
            unit["selected_max_token_repetition"] >= 4 for unit in units
        ),
        "placeholder_reference_units": [
            unit["verse_reference"] for unit in units if unit["placeholder_reference"]
        ],
        "posthoc_sensitivity_excluding_placeholder_reference": {
            "units": len(usable_units),
            "selected_minus_expected_chrf": float(usable_effects.mean()),
            "selected_minus_expected_chrf_ci": list(
                _interval(usable_effects, 20260826)
            ),
            "positive_units": int((usable_effects > 0).sum()),
            "mean_ter_improvement": float(usable_ter.mean()),
            "longest_matches": sum(
                unit["selected_candidate"] == unit["longest_candidate"]
                for unit in usable_units
            ),
        },
        "total_reported_cost": float(sum(row["completion"]["cost"] or 0 for row in rows)),
        "cost_multiplier_vs_one_draw": 3.0,
        "passes_numeric_rule": bool(
            effects.mean() >= 0.75
            and _interval(effects, 20260826)[0] > 0
            and (effects > 0).sum() >= 8
            and ter_improvements.mean() >= 0
            and longest_matches <= 6
            and not any(unit["selected_foreign_script"] for unit in units)
        ),
        "units": units,
    }
    output = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    (run_dir / "selection_analysis.json").write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
