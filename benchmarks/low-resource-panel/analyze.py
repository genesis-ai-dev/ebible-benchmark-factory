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


def macro_arm(rows: list[dict], arm: str) -> dict:
    by_language: dict[str, list[float]] = defaultdict(list)
    prompt_tokens: list[int] = []
    completion_tokens: list[int] = []
    costs: list[float] = []
    failures = 0
    script_checks: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        if row["arm"] != arm:
            continue
        language = row["metadata"]["language_code"]
        by_language[language].append(float(row["metrics"]["chrf"]))
        completion = row["completion"]
        prompt_tokens.append(int(completion.get("prompt_tokens") or 0))
        completion_tokens.append(int(completion.get("completion_tokens") or 0))
        if completion.get("cost") is not None:
            costs.append(float(completion["cost"]))
        failures += int(bool(completion.get("error")))
        script_check = uses_expected_script(
            row["translated_text"], row["metadata"]["target_script"]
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


def render_report(payload: dict) -> str:
    lines = [
        "# Low-resource multilingual panel result",
        "",
        (
            "The inferential unit is the language. Means weight all panel "
            "languages equally; intervals hierarchically resample languages and "
            "held-out verses."
        ),
        "",
        "## Macro-average quality",
        "",
        "| Model | 0 examples | 10 examples | 10−0 effect (95% CI) |",
        "|---|---:|---:|---:|",
    ]
    for model in payload["models"]:
        key = model["key"]
        zero = payload["arms"][f"{key}_k00"]["macro_mean_chrf"]
        ten = payload["arms"][f"{key}_k10"]["macro_mean_chrf"]
        effect = payload["context_effects"][key]
        lines.append(
            f"| {model['label']} | {zero:.2f} | {ten:.2f} | "
            f"{effect['mean_difference']:+.2f} "
            f"`[{effect['ci_low']:+.2f}, {effect['ci_high']:+.2f}]` |"
        )
    lines.extend(
        [
            "",
            "## Pairwise model effects at 10 examples",
            "",
            "| Contrast | chrF effect (95% CI) | Holm-adjusted p |",
            "|---|---:|---:|",
        ]
    )
    for name, effect in payload["model_effects_at_10"].items():
        lines.append(
            f"| {name} | {effect['mean_difference']:+.2f} "
            f"`[{effect['ci_low']:+.2f}, {effect['ci_high']:+.2f}]` | "
            f"{effect['holm_adjusted_p']:.4f} |"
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
        compliance = payload["arms"][f"{model['key']}_k10"][
            "non_latin_script_compliance"
        ]
        values = [f"{100 * compliance.get(code, 0):.0f}%" for code in non_latin_codes]
        lines.append(f"| {model['label']} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "## Decision status",
            "",
            payload["decision"],
            "",
            (
                f"Reported API cost: ${payload['execution']['reported_cost_usd']:.4f}; "
                f"failures: {payload['execution']['failures']} of "
                f"{payload['execution']['trials']} calls."
            ),
            "",
            (
                "This panel supports claims only about the selected underrepresented "
                "languages and model versions. A high zero-shot score is reported as "
                "evidence against the assumption that a particular panel language is "
                "difficult for these models; it is never removed post hoc."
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

    expected_arms = [
        f"{model['key']}_k{count:02d}"
        for model in models
        for count in (0, 10)
    ]
    arms = {arm: macro_arm(rows, arm) for arm in expected_arms}
    if any(summary["languages"] != len(plan["language_panel"]) for summary in arms.values()):
        raise ValueError("At least one arm is missing a panel language")

    context_effects = {}
    for model in models:
        key = model["key"]
        context_effects[key] = hierarchical_effect(
            rows,
            f"{key}_k10",
            f"{key}_k00",
            samples=samples,
            seed=stable_seed(seed, key, "context"),
            practical_margin=margin,
        )

    model_effects = {}
    for left, right in itertools.combinations(models, 2):
        name = f"{left['key']}_minus_{right['key']}"
        model_effects[name] = hierarchical_effect(
            rows,
            f"{left['key']}_k10",
            f"{right['key']}_k10",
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

    ranked = sorted(
        models,
        key=lambda model: arms[f"{model['key']}_k10"]["macro_mean_chrf"],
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
        decision = (
            f"{ranked[0]['label']} is the resolved panel winner at 10 examples. "
            "Check per-language effects and operational failures before promotion."
        )
    else:
        decision = (
            "No single model is a resolved general winner across the panel. Treat "
            "the ranking as descriptive and use per-language results or a larger "
            "confirmation panel for the production choice."
        )

    payload = {
        "analysis_status": "predeclared language-clustered panel analysis",
        "run_id": manifest.get("run_id", run.name),
        "models": models,
        "languages": list(plan["language_panel"]),
        "arms": arms,
        "context_effects": context_effects,
        "model_effects_at_10": model_effects,
        "decision": decision,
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
