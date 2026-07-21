#!/usr/bin/env python3
"""Language-clustered analysis for a completed low-resource panel run."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.sampling import stable_seed
from ebiblebench.statistics import holm_adjust


SCRIPT_RANGES = {
    "Syriac": ((0x0700, 0x074F),),
    "Devanagari": ((0x0900, 0x097F),),
    "Odia": ((0x0B00, 0x0B7F),),
}


def uses_expected_script(text: str, script: str) -> bool | None:
    ranges = SCRIPT_RANGES.get(script)
    if ranges is None:
        return None
    return any(
        start <= ord(character) <= end
        for character in text
        for start, end in ranges
    )


def load_rows(run: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (run / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]


def hierarchical_effect(
    rows: list[dict],
    treatment: str,
    baseline: str,
    *,
    samples: int,
    seed: int,
    practical_margin: float,
) -> dict:
    by_arm: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        by_arm[row["arm"]][row["unit_id"]] = row
    common = sorted(set(by_arm[treatment]).intersection(by_arm[baseline]))
    by_language: dict[str, list[float]] = defaultdict(list)
    for unit in common:
        treatment_row = by_arm[treatment][unit]
        baseline_row = by_arm[baseline][unit]
        language = treatment_row["metadata"]["language_code"]
        if language != baseline_row["metadata"]["language_code"]:
            raise ValueError(f"Language mismatch for {unit}")
        by_language[language].append(
            float(treatment_row["metrics"]["chrf"])
            - float(baseline_row["metrics"]["chrf"])
        )
    languages = sorted(by_language)
    if len(languages) < 2:
        raise ValueError("At least two languages are required")

    language_means = [float(np.mean(by_language[language])) for language in languages]
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(samples, dtype=float)
    for sample_number in range(samples):
        selected_languages = rng.integers(0, len(languages), len(languages))
        sampled_language_means = []
        for language_number in selected_languages:
            values = np.asarray(by_language[languages[language_number]], dtype=float)
            sampled = rng.choice(values, len(values), replace=True)
            sampled_language_means.append(float(np.mean(sampled)))
        bootstrap[sample_number] = float(np.mean(sampled_language_means))

    low, high = np.percentile(bootstrap, [2.5, 97.5])
    tail = min(int(np.sum(bootstrap <= 0)), int(np.sum(bootstrap >= 0)))
    sd = float(np.std(language_means, ddof=1))
    return {
        "treatment": treatment,
        "baseline": baseline,
        "estimand": (
            "equal-language-weighted mean paired chrF difference, with a "
            "hierarchical bootstrap over languages and verses"
        ),
        "languages": len(languages),
        "paired_verses": len(common),
        "verses_per_language": {
            language: len(by_language[language]) for language in languages
        },
        "language_mean_differences": dict(zip(languages, language_means)),
        "mean_difference": float(np.mean(language_means)),
        "sd_across_language_means": sd,
        "standard_error_across_languages": sd / math.sqrt(len(languages)),
        "ci_low": float(low),
        "ci_high": float(high),
        "bootstrap_two_sided_p": min(1.0, 2 * (tail + 1) / (samples + 1)),
        "probability_mean_leq_zero": float(np.mean(bootstrap <= 0)),
        "probability_within_practical_band": float(
            np.mean(np.abs(bootstrap) < practical_margin)
        ),
        "observed_language_level_mde_80pct_power": (
            2.80 * sd / math.sqrt(len(languages))
        ),
    }


def optional_hierarchical_effect(*args, **kwargs) -> dict:
    """Return an explicit unavailable sensitivity instead of aborting analysis."""
    try:
        return hierarchical_effect(*args, **kwargs)
    except ValueError as error:
        return {
            "status": "unavailable",
            "reason": str(error),
            "languages": 0,
            "paired_verses": 0,
        }


def rows_at_count(rows: list[dict], count: int) -> list[dict]:
    return [
        row
        for row in rows
        if int(row["metadata"]["retrieved_example_count"]) == count
    ]


def context_rows(rows: list[dict], model_key: str) -> list[dict]:
    """Re-key matched anchors so context counts become paired analysis arms."""
    selected = []
    for row in rows:
        metadata = row["metadata"]
        if row["arm"] != model_key or not metadata["anchor_for_context_curve"]:
            continue
        count = int(metadata["retrieved_example_count"])
        selected.append(
            {
                **row,
                "arm": f"k{count:02d}",
                "unit_id": metadata["source_block_id"],
            }
        )
    return selected


def macro_cell(
    rows: list[dict], model_key: str, count: int, *, anchor_only: bool = False
) -> dict:
    by_language: dict[str, list[float]] = defaultdict(list)
    prompt_tokens: list[int] = []
    completion_tokens: list[int] = []
    costs: list[float] = []
    failures = 0
    script_checks: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        metadata = row["metadata"]
        if row["arm"] != model_key:
            continue
        if int(metadata["retrieved_example_count"]) != count:
            continue
        if anchor_only and not metadata["anchor_for_context_curve"]:
            continue
        language = metadata["language_code"]
        by_language[language].append(float(row["metrics"]["chrf"]))
        completion = row["completion"]
        prompt_tokens.append(int(completion.get("prompt_tokens") or 0))
        completion_tokens.append(int(completion.get("completion_tokens") or 0))
        if completion.get("cost") is not None:
            costs.append(float(completion["cost"]))
        failures += int(bool(completion.get("error")))
        script_check = uses_expected_script(
            row["translated_text"], metadata["target_script"]
        )
        if script_check is not None:
            script_checks[language].append(script_check)
    language_means = {
        language: float(np.mean(values))
        for language, values in sorted(by_language.items())
    }
    return {
        "languages": len(language_means),
        "verses": sum(len(values) for values in by_language.values()),
        "macro_mean_chrf": float(np.mean(list(language_means.values()))),
        "per_language_mean_chrf": language_means,
        "mean_prompt_tokens": float(np.mean(prompt_tokens)),
        "mean_completion_tokens": float(np.mean(completion_tokens)),
        "reported_cost_usd": float(sum(costs)) if costs else None,
        "failures": failures,
        "non_latin_script_compliance": {
            language: float(np.mean(checks))
            for language, checks in sorted(script_checks.items())
        },
    }


def successful_pair_rows(
    rows: list[dict], treatment: str, baseline: str
) -> list[dict]:
    successful: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row["arm"] in {treatment, baseline} and not row["completion"].get("error"):
            successful[row["arm"]].add(row["unit_id"])
    common = successful[treatment].intersection(successful[baseline])
    return [
        row
        for row in rows
        if row["arm"] in {treatment, baseline} and row["unit_id"] in common
    ]


def successful_context_rows(rows: list[dict]) -> list[dict]:
    by_unit: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_unit[row["unit_id"]].append(row)
    complete = {
        unit
        for unit, unit_rows in by_unit.items()
        if len(unit_rows) == 3
        and {row["arm"] for row in unit_rows} == {"k00", "k03", "k10"}
        and all(not row["completion"].get("error") for row in unit_rows)
    }
    return [row for row in rows if row["unit_id"] in complete]


def render_report(payload: dict) -> str:
    labels = {model["key"]: model["label"] for model in payload["models"]}
    lines = [
        "# Low-resource multilingual panel result",
        "",
        (
            "This is a budgeted screen. The inferential unit is the language, "
            "and every macro mean weights the eight panel languages equally."
        ),
        "",
        "## Primary model comparison at 10 examples",
        "",
        "| Model | Mean chrF++ | Failures | Reported cost |",
        "|---|---:|---:|---:|",
    ]
    for model in payload["models"]:
        key = model["key"]
        ten = payload["cells"][f"{key}_k10"]
        lines.append(
            f"| {model['label']} | {ten['macro_mean_chrf']:.2f} | "
            f"{ten['failures']}/{ten['verses']} | "
            f"${ten['reported_cost_usd']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Each model receives the same three k=10 verses in every language.",
            "",
            "## Matched anchor context curve",
            "",
            (
                "| Model | 0 examples chrF (failures) | 3 examples chrF "
                "(failures) | 10 examples chrF (failures) | 3−0 (95% CI) | "
                "10−3 (95% CI) |"
            ),
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for model in payload["models"]:
        key = model["key"]
        zero = payload["anchor_cells"][f"{key}_k00"]
        three = payload["anchor_cells"][f"{key}_k03"]
        ten = payload["anchor_cells"][f"{key}_k10"]
        three_effect = payload["context_effects"][key]["three_minus_zero"]
        ten_effect = payload["context_effects"][key]["ten_minus_three"]
        lines.append(
            f"| {model['label']} | {zero['macro_mean_chrf']:.2f} "
            f"({zero['failures']}/{zero['verses']}) | "
            f"{three['macro_mean_chrf']:.2f} "
            f"({three['failures']}/{three['verses']}) | "
            f"{ten['macro_mean_chrf']:.2f} "
            f"({ten['failures']}/{ten['verses']}) | "
            f"{three_effect['mean_difference']:+.2f} "
            f"`[{three_effect['ci_low']:+.2f}, {three_effect['ci_high']:+.2f}]` | "
            f"{ten_effect['mean_difference']:+.2f} "
            f"`[{ten_effect['ci_low']:+.2f}, {ten_effect['ci_high']:+.2f}]` |"
        )
    lines.extend(
        [
            "",
            "Every value in this table uses the same one anchor verse per language. "
            "The primary k=10 comparison above additionally uses two independent "
            "verses per language.",
            "",
            "## Pairwise model effects at 10 examples",
            "",
            "| Contrast | chrF effect (95% CI) | Holm-adjusted p |",
            "|---|---:|---:|",
        ]
    )
    for name, effect in payload["model_effects_at_10"].items():
        left, right = name.split("_minus_")
        lines.append(
            f"| {labels[left]} − {labels[right]} | "
            f"{effect['mean_difference']:+.2f} "
            f"`[{effect['ci_low']:+.2f}, {effect['ci_high']:+.2f}]` | "
            f"{effect['holm_adjusted_p']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Post-hoc successful-output sensitivity at 10 examples",
            "",
            "| Contrast | Successful pairs | chrF effect (95% CI) |",
            "|---|---:|---:|",
        ]
    )
    for name, effect in payload["successful_output_model_sensitivity"].items():
        left, right = name.split("_minus_")
        if effect.get("status") == "unavailable":
            lines.append(
                f"| {labels[left]} − {labels[right]} | 0 | NA |"
            )
            continue
        lines.append(
            f"| {labels[left]} − {labels[right]} | {effect['paired_verses']} | "
            f"{effect['mean_difference']:+.2f} "
            f"`[{effect['ci_low']:+.2f}, {effect['ci_high']:+.2f}]` |"
        )
    lines.extend(
        [
            "",
            (
                "This post-hoc diagnostic excludes a verse if either model failed; "
                "the primary intent-to-treat analysis above retains failures as zero."
            ),
            "",
            "## Post-hoc successful-triplet context sensitivity",
            "",
            "| Model | Complete languages | 3−0 (95% CI) | 10−3 (95% CI) |",
            "|---|---:|---:|---:|",
        ]
    )
    for model in payload["models"]:
        effects = payload["successful_triplet_context_sensitivity"][model["key"]]
        three = effects["three_minus_zero"]
        ten = effects["ten_minus_three"]
        if three.get("status") == "unavailable" or ten.get("status") == "unavailable":
            lines.append(f"| {model['label']} | 0 | NA | NA |")
            continue
        lines.append(
            f"| {model['label']} | {three['languages']} | "
            f"{three['mean_difference']:+.2f} "
            f"`[{three['ci_low']:+.2f}, {three['ci_high']:+.2f}]` | "
            f"{ten['mean_difference']:+.2f} "
            f"`[{ten['ci_low']:+.2f}, {ten['ci_high']:+.2f}]` |"
        )
    lines.extend(
        [
            "",
            (
                "This diagnostic retains only languages with successful outputs at "
                "all three counts. It is vulnerable to selection bias and does not "
                "replace the intent-to-treat context curve."
            ),
        ]
    )
    non_latin_codes = [
        language["code"]
        for language in payload["languages"]
        if language["script"] != "Latin"
    ]
    lines.extend(
        [
            "",
            "## Expected-script compliance at 10 examples",
            "",
            "| Model | " + " | ".join(non_latin_codes) + " |",
            "|---|" + "---:|" * len(non_latin_codes),
        ]
    )
    for model in payload["models"]:
        compliance = payload["cells"][f"{model['key']}_k10"][
            "non_latin_script_compliance"
        ]
        values = [f"{100 * compliance.get(code, 0):.0f}%" for code in non_latin_codes]
        lines.append(f"| {model['label']} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "## Decision status",
            "",
            payload["model_decision"],
            "",
            payload["context_decision"],
            "",
            (
                f"Reported API cost: ${payload['execution']['reported_cost_usd']:.4f}; "
                f"failures: {payload['execution']['failures']} of "
                f"{payload['execution']['trials']} calls."
            ),
            "",
            (
                "This screen can identify large, consistent differences. Small or "
                "language-dependent differences require a new confirmation panel."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--bootstrap-samples", type=int)
    args = parser.parse_args()
    run = args.run.expanduser().resolve()
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    rows = load_rows(run)
    plan = manifest["plan"]
    models = list(plan["models"])
    samples = args.bootstrap_samples or int(plan["inference"]["bootstrap_samples"])
    seed = int(plan["sampling"]["seed"])
    margin = float(plan["inference"]["practical_difference_chrf"])

    cells = {
        f"{model['key']}_k{count:02d}": macro_cell(rows, model["key"], count)
        for model in models
        for count in (0, 3, 10)
    }
    language_count = len(plan["language_panel"])
    if any(summary["languages"] != language_count for summary in cells.values()):
        raise ValueError("At least one model/count cell is missing a panel language")
    anchor_cells = {
        f"{model['key']}_k{count:02d}": macro_cell(
            rows, model["key"], count, anchor_only=True
        )
        for model in models
        for count in (0, 3, 10)
    }

    context_effects = {}
    successful_context_sensitivity = {}
    for model in models:
        key = model["key"]
        matched = context_rows(rows, key)
        context_effects[key] = {
            "three_minus_zero": hierarchical_effect(
                matched,
                "k03",
                "k00",
                samples=samples,
                seed=stable_seed(seed, key, "three-minus-zero"),
                practical_margin=margin,
            ),
            "ten_minus_three": hierarchical_effect(
                matched,
                "k10",
                "k03",
                samples=samples,
                seed=stable_seed(seed, key, "ten-minus-three"),
                practical_margin=margin,
            ),
            "ten_minus_zero": hierarchical_effect(
                matched,
                "k10",
                "k00",
                samples=samples,
                seed=stable_seed(seed, key, "ten-minus-zero"),
                practical_margin=margin,
            ),
        }
        successful_matched = successful_context_rows(matched)
        successful_context_sensitivity[key] = {
            "three_minus_zero": optional_hierarchical_effect(
                successful_matched,
                "k03",
                "k00",
                samples=samples,
                seed=stable_seed(seed, key, "successful-three-minus-zero"),
                practical_margin=margin,
            ),
            "ten_minus_three": optional_hierarchical_effect(
                successful_matched,
                "k10",
                "k03",
                samples=samples,
                seed=stable_seed(seed, key, "successful-ten-minus-three"),
                practical_margin=margin,
            ),
            "ten_minus_zero": optional_hierarchical_effect(
                successful_matched,
                "k10",
                "k00",
                samples=samples,
                seed=stable_seed(seed, key, "successful-ten-minus-zero"),
                practical_margin=margin,
            ),
        }

    model_effects = {}
    ten_rows = rows_at_count(rows, 10)
    for left, right in itertools.combinations(models, 2):
        name = f"{left['key']}_minus_{right['key']}"
        model_effects[name] = hierarchical_effect(
            ten_rows,
            left["key"],
            right["key"],
            samples=samples,
            seed=stable_seed(seed, name, "models-at-10"),
            practical_margin=margin,
        )
    adjusted = holm_adjust(
        {
            name: float(effect["bootstrap_two_sided_p"])
            for name, effect in model_effects.items()
        }
    )
    for name, value in adjusted.items():
        model_effects[name]["holm_adjusted_p"] = value

    successful_model_sensitivity = {}
    for left, right in itertools.combinations(models, 2):
        name = f"{left['key']}_minus_{right['key']}"
        complete_rows = successful_pair_rows(
            ten_rows, left["key"], right["key"]
        )
        successful_model_sensitivity[name] = optional_hierarchical_effect(
            complete_rows,
            left["key"],
            right["key"],
            samples=samples,
            seed=stable_seed(seed, name, "successful-models-at-10"),
            practical_margin=margin,
        )

    ranked = sorted(
        models,
        key=lambda model: cells[f"{model['key']}_k10"]["macro_mean_chrf"],
        reverse=True,
    )
    candidate = ranked[0]["key"]
    decisive = True
    for other in ranked[1:]:
        forward = f"{candidate}_minus_{other['key']}"
        reverse = f"{other['key']}_minus_{candidate}"
        if forward in model_effects:
            effect = model_effects[forward]
            lower = effect["ci_low"]
        else:
            effect = model_effects[reverse]
            lower = -effect["ci_high"]
        decisive = decisive and lower > 0 and effect["holm_adjusted_p"] < 0.05
    if decisive:
        model_decision = (
            f"{ranked[0]['label']} is the resolved panel winner at 10 examples. "
            "Confirm on a new panel before making a universal model policy."
        )
    else:
        model_decision = (
            "No single model is a resolved general winner across the panel. Treat "
            "the ranking as a screening result and inspect per-language effects."
        )

    winning_context = context_effects[candidate]
    if (
        winning_context["ten_minus_zero"]["ci_low"] > 0
        and winning_context["ten_minus_three"]["ci_low"] > 0
    ):
        context_decision = (
            f"For {ranked[0]['label']}, ten examples resolved above both zero and "
            "three on the matched anchors."
        )
    elif (
        winning_context["three_minus_zero"]["ci_low"] > 0
        and winning_context["ten_minus_three"]["ci_low"] <= 0
        and winning_context["ten_minus_three"]["ci_high"] >= 0
    ):
        context_decision = (
            f"For {ranked[0]['label']}, three examples resolved above zero, but ten "
            "did not resolve above three. Three is the best-supported economical "
            "setting in this screen; this design cannot establish equivalence or a "
            "true optimum."
        )
    else:
        context_decision = (
            "The 0/3/10 curve is directional only unless the matched anchor "
            "intervals clearly separate; use a larger paired run to settle small gains."
        )

    payload = {
        "analysis_status": "predeclared budgeted language-clustered panel screen",
        "run_id": manifest.get("run_id", run.name),
        "models": models,
        "languages": list(plan["language_panel"]),
        "cells": cells,
        "anchor_cells": anchor_cells,
        "context_effects": context_effects,
        "successful_triplet_context_sensitivity": successful_context_sensitivity,
        "model_effects_at_10": model_effects,
        "successful_output_model_sensitivity": successful_model_sensitivity,
        "model_decision": model_decision,
        "context_decision": context_decision,
        "execution": {
            "trials": len(rows),
            "failures": sum(bool(row["completion"].get("error")) for row in rows),
            "format_repairs": sum(bool(row["format_repair_used"]) for row in rows),
            "normal_stops": sum(
                row["completion"].get("finish_reason") == "stop" for row in rows
            ),
            "actual_model_counts": dict(
                Counter(
                    row["completion"].get("actual_model") or "<missing>"
                    for row in rows
                )
            ),
            "provider_counts": dict(
                Counter(
                    row["completion"].get("provider") or "<missing>"
                    for row in rows
                )
            ),
            "reported_cost_usd": sum(
                float(row["completion"].get("cost") or 0.0) for row in rows
            ),
        },
    }
    (run / "panel-analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (run / "panel-report.md").write_text(render_report(payload), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
