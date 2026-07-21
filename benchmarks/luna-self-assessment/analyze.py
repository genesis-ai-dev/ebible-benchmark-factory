#!/usr/bin/env python3
"""Evaluate Luna's reported quality against held-out reference agreement."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.corpus import file_sha256
from ebiblebench.sampling import stable_seed


SCORE_RE = re.compile(r"<quality_score>\s*(\d{1,3})\s*</quality_score>", re.I)
REVIEW_RE = re.compile(r"<needs_review>\s*(true|false)\s*</needs_review>", re.I)


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2 + 1
        start = end
    return ranks


def _pearson(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 3 or np.std(left) == 0 or np.std(right) == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    return _pearson(_rank(left), _rank(right))


def _within_language_spearman(rows: list[dict]) -> float:
    by_language = defaultdict(list)
    for row in rows:
        by_language[row["language_code"]].append(row)
    score_residuals = []
    chrf_residuals = []
    for language_rows in by_language.values():
        score_mean = np.mean([row["quality_score"] for row in language_rows])
        chrf_mean = np.mean([row["chrf"] for row in language_rows])
        score_residuals.extend(row["quality_score"] - score_mean for row in language_rows)
        chrf_residuals.extend(row["chrf"] - chrf_mean for row in language_rows)
    return _spearman(np.asarray(score_residuals), np.asarray(chrf_residuals))


def _block_bootstrap(rows: list[dict], statistic, seed: int, samples: int = 20_000):
    languages = sorted({row["language_code"] for row in rows})
    slots = sorted({row["shared_verse_slot"] for row in rows})
    lookup = {(row["language_code"], row["shared_verse_slot"]): row for row in rows}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(samples):
        chosen_languages = rng.choice(languages, len(languages), replace=True)
        chosen_slots = rng.choice(slots, len(slots), replace=True)
        sample = [lookup[(str(code), int(slot))] for code in chosen_languages for slot in chosen_slots]
        value = statistic(sample)
        if not math.isnan(value):
            values.append(value)
    if not values:
        return [float("nan"), float("nan")]
    return [float(value) for value in np.quantile(values, [0.025, 0.975])]


def _mean_score_correlation(rows: list[dict]) -> float:
    return _spearman(
        np.asarray([row["quality_score"] for row in rows]),
        np.asarray([row["chrf"] for row in rows]),
    )


def _mean_parent_change(rows: list[dict]) -> float:
    return float(np.mean([row["chrf"] - row["parent_chrf"] for row in rows]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    benchmark = Path(__file__).parent.resolve()
    plan = __import__("yaml").safe_load((benchmark / "plan.yaml").read_text())
    parent_config = plan["prompt_parent"]
    parent_path = (benchmark / parent_config["trials_file"]).resolve()
    if file_sha256(parent_path) != parent_config["trials_sha256"]:
        raise ValueError("Frozen parent changed")
    parents = {
        row["trial_id"]: row
        for row in (
            json.loads(line)
            for line in parent_path.read_text(encoding="utf-8").splitlines()
            if line
        )
    }
    trial_rows = [
        json.loads(line)
        for line in (run_dir / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(trial_rows) != 40:
        raise ValueError("Expected forty completed self-assessment rows")

    parsed = []
    invalid = []
    for row in trial_rows:
        score_match = SCORE_RE.search(row["raw_output"])
        review_match = REVIEW_RE.search(row["raw_output"])
        score = int(score_match.group(1)) if score_match else None
        review = review_match.group(1).casefold() == "true" if review_match else None
        schema_valid = (
            score is not None
            and 0 <= score <= 100
            and review is not None
            and review == (score < 70)
        )
        if not schema_valid:
            invalid.append(row["trial_id"])
            continue
        parent = parents[row["metadata"]["parent_trial_id"]]
        parsed.append(
            {
                "trial_id": row["trial_id"],
                "language_code": row["metadata"]["language_code"],
                "language_name": row["metadata"]["language_name"],
                "target_script": row["metadata"]["target_script"],
                "shared_verse_slot": int(row["metadata"]["shared_verse_slot"]),
                "verse_reference": row["metadata"]["verse_reference"],
                "source_text": row["source_text"],
                "reference_text": row["reference_text"],
                "translation": row["translated_text"],
                "quality_score": score,
                "needs_review": review,
                "chrf": float(row["metrics"]["chrf"]),
                "ter": float(row["metrics"]["ter"]),
                "parent_translation": parent["translated_text"],
                "parent_chrf": float(parent["metrics"]["chrf"]),
                "parent_ter": float(parent["metrics"]["ter"]),
                "completion_error": row["completion"]["error"],
                "format_complete": row["format_contract_complete"],
            }
        )

    valid_scores = np.asarray([row["quality_score"] for row in parsed], dtype=float)
    chrf = np.asarray([row["chrf"] for row in parsed], dtype=float)
    ter_quality = -np.asarray([row["ter"] for row in parsed], dtype=float)
    overall = _spearman(valid_scores, chrf)
    within = _within_language_spearman(parsed)
    ter_rho = _spearman(valid_scores, ter_quality)
    overall_ci = _block_bootstrap(
        parsed, _mean_score_correlation, stable_seed(20260829, "overall")
    )
    within_ci = _block_bootstrap(
        parsed, _within_language_spearman, stable_seed(20260829, "within")
    )
    parent_change = _mean_parent_change(parsed)
    parent_change_ci = _block_bootstrap(
        parsed, _mean_parent_change, stable_seed(20260829, "parent-change")
    )

    sorted_rows = sorted(parsed, key=lambda row: (row["quality_score"], row["trial_id"]))
    quartiles = []
    for number, indices in enumerate(np.array_split(np.arange(len(sorted_rows)), 4), 1):
        group = [sorted_rows[int(index)] for index in indices]
        quartiles.append(
            {
                "quartile": number,
                "count": len(group),
                "score_min": min(row["quality_score"] for row in group),
                "score_max": max(row["quality_score"] for row in group),
                "mean_quality_score": float(np.mean([row["quality_score"] for row in group])),
                "mean_chrf": float(np.mean([row["chrf"] for row in group])),
                "mean_ter": float(np.mean([row["ter"] for row in group])),
            }
        )

    by_language = defaultdict(list)
    for row in parsed:
        by_language[row["language_code"]].append(row)
    languages = []
    for code, rows in sorted(by_language.items()):
        languages.append(
            {
                "code": code,
                "name": rows[0]["language_name"],
                "count": len(rows),
                "mean_quality_score": float(np.mean([row["quality_score"] for row in rows])),
                "mean_chrf": float(np.mean([row["chrf"] for row in rows])),
                "score_chrf_spearman": _spearman(
                    np.asarray([row["quality_score"] for row in rows]),
                    np.asarray([row["chrf"] for row in rows]),
                ),
                "needs_review": sum(row["needs_review"] for row in rows),
            }
        )
    between_language = _spearman(
        np.asarray([row["mean_quality_score"] for row in languages]),
        np.asarray([row["mean_chrf"] for row in languages]),
    )
    flagged = [row for row in parsed if row["needs_review"]]
    unflagged = [row for row in parsed if not row["needs_review"]]
    actual_bottom_threshold = float(np.quantile(chrf, 0.25))
    actual_bottom = [row for row in parsed if row["chrf"] <= actual_bottom_threshold]
    flagged_bottom = [row for row in flagged if row["chrf"] <= actual_bottom_threshold]

    numeric_pass = bool(
        len(parsed) >= 36
        and overall >= 0.30
        and overall_ci[0] > 0
        and within >= 0.20
        and within_ci[0] > 0
        and ter_rho >= 0.20
        and parent_change >= -1.0
    )
    result = {
        "status": "complete",
        "run_id": run_dir.name,
        "question": "Can Luna estimate the quality of its own low-resource translations?",
        "schema_valid_rows": len(parsed),
        "schema_invalid_rows": invalid,
        "schema_valid_rate": len(parsed) / len(trial_rows),
        "overall_score_chrf_spearman": overall,
        "overall_score_chrf_block_bootstrap_ci": overall_ci,
        "within_language_centered_spearman": within,
        "within_language_block_bootstrap_ci": within_ci,
        "between_language_mean_spearman": between_language,
        "score_vs_negative_ter_spearman": ter_rho,
        "quality_score_distribution": {
            "minimum": float(np.min(valid_scores)),
            "median": float(np.median(valid_scores)),
            "maximum": float(np.max(valid_scores)),
            "unique_values": len(set(valid_scores.tolist())),
            "mean": float(np.mean(valid_scores)),
        },
        "translation_effect_vs_parent": {
            "mean_chrf_change": parent_change,
            "block_bootstrap_ci": parent_change_ci,
            "parent_mean_chrf": float(np.mean([row["parent_chrf"] for row in parsed])),
            "self_assessment_prompt_mean_chrf": float(np.mean(chrf)),
        },
        "review_flag": {
            "flagged": len(flagged),
            "unflagged": len(unflagged),
            "flagged_mean_chrf": float(np.mean([row["chrf"] for row in flagged])) if flagged else None,
            "unflagged_mean_chrf": float(np.mean([row["chrf"] for row in unflagged])) if unflagged else None,
            "actual_bottom_quartile_threshold_chrf": actual_bottom_threshold,
            "bottom_quartile_rows": len(actual_bottom),
            "flagged_bottom_quartile_rows": len(flagged_bottom),
            "bottom_quartile_recall": len(flagged_bottom) / len(actual_bottom) if actual_bottom else None,
            "flag_precision_for_bottom_quartile": len(flagged_bottom) / len(flagged) if flagged else None,
        },
        "score_quartiles": quartiles,
        "languages": languages,
        "passes_predeclared_numeric_rule": numeric_pass,
        "reported_cost": float(sum(row["completion"]["cost"] or 0 for row in trial_rows)),
        "failures": sum(bool(row["completion"]["error"]) for row in trial_rows),
        "format_contract_failures": sum(not row["format_contract_complete"] for row in trial_rows),
        "rows": parsed,
    }
    output = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    (run_dir / "self_assessment_analysis.json").write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
