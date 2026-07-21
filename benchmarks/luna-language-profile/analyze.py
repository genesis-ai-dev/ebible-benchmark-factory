#!/usr/bin/env python3
"""Blocked, language-aware analysis for the Luna capability profile."""

from __future__ import annotations

import argparse
import json
import math
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.corpus import normalize_text
from ebiblebench.sampling import stable_seed


TIER_ORDER = ("sparse", "moderate", "broad")
SCRIPT_RANGES = {
    "Syriac": ((0x0700, 0x074F),),
    "Bengali": ((0x0980, 0x09FF),),
    "Devanagari": ((0x0900, 0x097F),),
    "Tamil": ((0x0B80, 0x0BFF),),
    "Arabic": ((0x0600, 0x06FF), (0x0750, 0x077F)),
    "Odia": ((0x0B00, 0x0B7F),),
    "Han (Simplified)": ((0x4E00, 0x9FFF),),
    "Japanese": ((0x3040, 0x30FF),),
    "Cyrillic": ((0x0400, 0x04FF),),
}


def load_rows(run: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (run / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]


def uses_expected_script(text: str, script: str) -> bool:
    if script == "Latin":
        return any(
            character.isalpha() and "LATIN" in unicodedata.name(character, "")
            for character in text
        )
    ranges = SCRIPT_RANGES[script]
    return any(
        start <= ord(character) <= end
        for character in text
        for start, end in ranges
    )


def repetition_flag(text: str) -> bool:
    tokens = normalize_text(text).split()
    return len(tokens) >= 8 and max(Counter(tokens).values()) / len(tokens) >= 0.5


def interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    if total == 0:
        return 0.0, 1.0
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = (
        z
        * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total)
        / denominator
    )
    return center - half, center + half


def organized_scores(rows: list[dict]) -> dict[str, dict[str, dict[int, float]]]:
    scores: dict[str, dict[str, dict[int, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in rows:
        metadata = row["metadata"]
        scores[str(metadata["resource_tier"])][str(metadata["language_code"])][
            int(metadata["shared_verse_slot"])
        ] = float(row["metrics"]["chrf"])
    return scores


def blocked_bootstrap(rows: list[dict], samples: int, seed: int) -> dict:
    scores = organized_scores(rows)
    slots = sorted(
        {
            int(row["metadata"]["shared_verse_slot"])
            for row in rows
        }
    )
    languages = {
        tier: sorted(scores[tier])
        for tier in TIER_ORDER
    }
    rng = np.random.default_rng(seed)
    tier_draws = {tier: np.empty(samples, dtype=float) for tier in TIER_ORDER}
    overall_draws = np.empty(samples, dtype=float)

    for sample_number in range(samples):
        selected_slots = rng.choice(slots, len(slots), replace=True)
        sampled_language_values = []
        for tier in TIER_ORDER:
            selected_languages = rng.choice(
                languages[tier], len(languages[tier]), replace=True
            )
            values = [
                float(np.mean([scores[tier][code][int(slot)] for slot in selected_slots]))
                for code in selected_languages
            ]
            tier_draws[tier][sample_number] = float(np.mean(values))
            sampled_language_values.extend(values)
        overall_draws[sample_number] = float(np.mean(sampled_language_values))

    observed_tiers = {
        tier: float(
            np.mean(
                [
                    np.mean(list(scores[tier][code].values()))
                    for code in languages[tier]
                ]
            )
        )
        for tier in TIER_ORDER
    }
    tier_payload = {}
    for tier in TIER_ORDER:
        low, high = interval(tier_draws[tier])
        tier_payload[tier] = {
            "languages": len(languages[tier]),
            "mean_chrf": observed_tiers[tier],
            "ci_low": low,
            "ci_high": high,
        }
    overall_low, overall_high = interval(overall_draws)
    all_language_means = [
        float(np.mean(list(scores[tier][code].values())))
        for tier in TIER_ORDER
        for code in languages[tier]
    ]
    contrasts = {}
    for left, right in (
        ("broad", "sparse"),
        ("broad", "moderate"),
        ("moderate", "sparse"),
    ):
        draws = tier_draws[left] - tier_draws[right]
        low, high = interval(draws)
        contrasts[f"{left}_minus_{right}"] = {
            "mean_difference": observed_tiers[left] - observed_tiers[right],
            "ci_low": low,
            "ci_high": high,
            "probability_leq_zero": float(np.mean(draws <= 0)),
        }
    return {
        "estimand": (
            "equal-language mean sentence chrF with a blocked hierarchical "
            "bootstrap over languages within resource tier and shared verse slots"
        ),
        "overall": {
            "languages": len(all_language_means),
            "mean_chrf": float(np.mean(all_language_means)),
            "ci_low": overall_low,
            "ci_high": overall_high,
        },
        "tiers": tier_payload,
        "exploratory_tier_contrasts": contrasts,
    }


def language_profiles(rows: list[dict], samples: int, seed: int) -> list[dict]:
    by_language: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_language[str(row["metadata"]["language_code"])].append(row)
    profiles = []
    for code, language_rows in by_language.items():
        language_rows.sort(key=lambda row: row["metadata"]["shared_verse_slot"])
        metadata = language_rows[0]["metadata"]
        values = np.asarray([row["metrics"]["chrf"] for row in language_rows])
        rng = np.random.default_rng(stable_seed(seed, "language-profile", code))
        boot = rng.choice(values, (samples, len(values)), replace=True).mean(axis=1)
        low, high = interval(boot)
        wrong_script = sum(
            bool(row["translated_text"].strip())
            and not uses_expected_script(
                row["translated_text"], row["metadata"]["target_script"]
            )
            for row in language_rows
        )
        failures = sum(bool(row["completion"].get("error")) for row in language_rows)
        operational_issues = sum(
            bool(row["completion"].get("error"))
            or (
                bool(row["translated_text"].strip())
                and not uses_expected_script(
                    row["translated_text"], row["metadata"]["target_script"]
                )
            )
            for row in language_rows
        )
        issue_low, issue_high = wilson_interval(operational_issues, len(language_rows))
        profiles.append(
            {
                "code": code,
                "name": metadata["language_name"],
                "tier": metadata["resource_tier"],
                "family": metadata["language_family"],
                "macroarea": metadata["language_macroarea"],
                "script": metadata["target_script"],
                "wikipedia_articles": metadata["wikipedia_articles"],
                "mean_chrf": float(np.mean(values)),
                "ci_low": low,
                "ci_high": high,
                "verse_chrf": [float(value) for value in values],
                "failures": failures,
                "wrong_script": wrong_script,
                "operational_issues": operational_issues,
                "operational_issue_rate_wilson_95": [issue_low, issue_high],
                "format_repairs": sum(
                    bool(row.get("format_repair_used")) for row in language_rows
                ),
                "source_copies": sum(
                    normalize_text(row["translated_text"])
                    == normalize_text(row["source_text"])
                    for row in language_rows
                ),
                "repetition_flags": sum(
                    repetition_flag(row["translated_text"]) for row in language_rows
                ),
                "mean_prompt_tokens": float(
                    np.mean([row["completion"]["prompt_tokens"] for row in language_rows])
                ),
                "reported_cost_usd": float(
                    sum(float(row["completion"].get("cost") or 0) for row in language_rows)
                ),
                "operational_failure_flag": operational_issues >= 2,
                "quality_watch_flag": float(np.mean(values)) < 20,
            }
        )
    return sorted(profiles, key=lambda row: (TIER_ORDER.index(row["tier"]), -row["mean_chrf"]))


def render_report(payload: dict) -> str:
    overall = payload["profile_estimates"]["overall"]
    lines = [
        "# GPT-5.6 Luna language capability profile",
        "",
        (
            f"Across 20 languages at 20 approved examples, Luna averaged "
            f"{overall['mean_chrf']:.2f} chrF++ "
            f"`[{overall['ci_low']:.2f}, {overall['ci_high']:.2f}]`."
        ),
        "",
        "## Written-resource tiers",
        "",
        "| Tier | Languages | Mean chrF++ (95% CI) | Operational issues |",
        "|---|---:|---:|---:|",
    ]
    for tier in TIER_ORDER:
        cell = payload["profile_estimates"]["tiers"][tier]
        profiles = [row for row in payload["languages"] if row["tier"] == tier]
        lines.append(
            f"| {tier.title()} | {cell['languages']} | {cell['mean_chrf']:.2f} "
            f"`[{cell['ci_low']:.2f}, {cell['ci_high']:.2f}]` | "
            f"{sum(row['operational_issues'] for row in profiles)}/{5 * len(profiles)} |"
        )
    lines.extend(
        [
            "",
            "Tier is a frozen Wikipedia/FLORES written-resource proxy, not measured model training exposure.",
            "",
            "## Per-language profile",
            "",
            "| Tier | Language | Mean chrF++ (95% verse-bootstrap CI) | Issues | Repairs | Cost | Flags |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in payload["languages"]:
        flags = []
        if row["operational_failure_flag"]:
            flags.append("operational")
        if row["quality_watch_flag"]:
            flags.append("quality watch")
        lines.append(
            f"| {row['tier']} | {row['name']} (`{row['code']}`) | "
            f"{row['mean_chrf']:.2f} `[{row['ci_low']:.2f}, {row['ci_high']:.2f}]` | "
            f"{row['operational_issues']}/5 | {row['format_repairs']}/5 | "
            f"${row['reported_cost_usd']:.4f} | {', '.join(flags) or '—'} |"
        )
    lines.extend(
        [
            "",
            "## Exploratory tier contrasts",
            "",
            "| Contrast | chrF++ difference (95% CI) |",
            "|---|---:|",
        ]
    )
    for name, effect in payload["profile_estimates"]["exploratory_tier_contrasts"].items():
        lines.append(
            f"| {name.replace('_', ' ')} | {effect['mean_difference']:+.2f} "
            f"`[{effect['ci_low']:+.2f}, {effect['ci_high']:+.2f}]` |"
        )
    execution = payload["execution"]
    lines.extend(
        [
            "",
            "## Execution",
            "",
            (
                f"Exact model calls: {execution['exact_model_calls']}/100; reasoning-token calls: "
                f"{execution['calls_with_reasoning_tokens']}; unusable calls: {execution['failures']}; "
                f"format repairs: {execution['format_repairs']}; reported cost: "
                f"${execution['reported_cost_usd']:.4f}."
            ),
            "",
            "## Claim boundary",
            "",
            (
                "Five shared Bible verses per language provide a broad failure and quality screen, "
                "not a precise language ranking. Cross-language chrF also reflects morphology, "
                "orthography, and the age/style of the single eBible reference. Tier associations "
                "are descriptive rather than causal."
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
    if manifest.get("status") != "complete" or len(rows) != 100:
        raise ValueError("The immutable full profile must contain 100 completed rows")
    if {row["arm"] for row in rows} != {"luna56"}:
        raise ValueError("Unexpected arm in Luna capability profile")
    plan = manifest["plan"]
    samples = args.bootstrap_samples or int(plan["inference"]["bootstrap_samples"])
    seed = int(plan["sampling"]["seed"])
    profiles = language_profiles(rows, samples, seed)
    estimates = blocked_bootstrap(
        rows, samples, stable_seed(seed, "luna-language-profile")
    )
    execution = {
        "trials": len(rows),
        "failures": sum(bool(row["completion"].get("error")) for row in rows),
        "format_repairs": sum(bool(row.get("format_repair_used")) for row in rows),
        "exact_model_calls": sum(
            row["completion"].get("actual_model") == "openai/gpt-5.6-luna"
            for row in rows
        ),
        "calls_with_reasoning_tokens": sum(
            int(row["completion"].get("reasoning_tokens") or 0) > 0
            for row in rows
        ),
        "provider_counts": dict(
            Counter(row["completion"].get("provider") or "<missing>" for row in rows)
        ),
        "finish_reason_counts": dict(
            Counter(row["completion"].get("finish_reason") or "<missing>" for row in rows)
        ),
        "reported_cost_usd": float(
            sum(float(row["completion"].get("cost") or 0) for row in rows)
        ),
        "mean_prompt_tokens": float(
            np.mean([row["completion"]["prompt_tokens"] for row in rows])
        ),
    }
    payload = {
        "analysis_status": "predeclared Luna descriptive capability profile",
        "run_id": manifest["run_id"],
        "shared_verse_references": sorted(
            {
                (
                    int(row["metadata"]["shared_verse_slot"]),
                    row["metadata"]["verse_reference"],
                )
                for row in rows
            }
        ),
        "profile_estimates": estimates,
        "languages": profiles,
        "execution": execution,
    }
    (run / "profile-analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (run / "profile-report.md").write_text(
        render_report(payload), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
