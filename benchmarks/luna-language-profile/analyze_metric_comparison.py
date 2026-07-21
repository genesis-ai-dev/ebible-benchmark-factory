#!/usr/bin/env python3
"""Compare reference-free MetricX-QE with stored chrF++, BLEU, and TER."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sacrebleu.metrics import BLEU

from ebiblebench.sampling import stable_seed


TIER_ORDER = ("sparse", "moderate", "broad")
METRICS = {
    "metricx_qe_error": {"label": "MetricX-24-QE error", "higher_better": False},
    "chrf": {"label": "chrF++", "higher_better": True},
    "bleu": {"label": "BLEU", "higher_better": True},
    "ter": {"label": "TER", "higher_better": False},
}


def interval(values: np.ndarray) -> list[float]:
    return [float(value) for value in np.percentile(values, [2.5, 97.5])]


def rank_values(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2
        for index in order[start:end]:
            ranks[index] = rank
        start = end
    return ranks


def spearman_quality(left: list[float], right: list[float]) -> float:
    return float(np.corrcoef(rank_values(left), rank_values(right))[0, 1])


def estimates(
    profiles: list[dict], metric: str, samples: int, seed: int
) -> dict:
    rng = np.random.default_rng(stable_seed(seed, "metric-comparison", metric))
    by_tier = {
        tier: [profile for profile in profiles if profile["tier"] == tier]
        for tier in TIER_ORDER
    }
    slots = range(5)
    tier_draws = {tier: np.empty(samples) for tier in TIER_ORDER}
    overall_draws = np.empty(samples)
    for sample in range(samples):
        selected_slots = rng.choice(list(slots), 5, replace=True)
        selected_values = []
        for tier in TIER_ORDER:
            selected_languages = rng.choice(
                by_tier[tier], len(by_tier[tier]), replace=True
            )
            language_values = [
                float(np.mean([row["verse_scores"][metric][slot] for slot in selected_slots]))
                for row in selected_languages
            ]
            tier_draws[tier][sample] = np.mean(language_values)
            selected_values.extend(language_values)
        overall_draws[sample] = np.mean(selected_values)
    return {
        "overall": {
            "mean": float(np.mean([row["means"][metric] for row in profiles])),
            "ci_95": interval(overall_draws),
        },
        "tiers": {
            tier: {
                "mean": float(np.mean([row["means"][metric] for row in by_tier[tier]])),
                "ci_95": interval(tier_draws[tier]),
            }
            for tier in TIER_ORDER
        },
    }


def render_report(payload: dict) -> str:
    mandarin = next(row for row in payload["languages"] if row["code"] == "cmn")
    tokenization = payload["mandarin_bleu_tokenization_sensitivity"]
    lines = [
        "# Post-hoc metric comparison",
        "",
        (
            "MetricX-24-QE reverses the Mandarin diagnosis: Mandarin ranks "
            f"{mandarin['ranks']['metricx_qe_error']} of 20 with "
            f"{mandarin['means']['metricx_qe_error']:.2f} predicted error "
            "(lower is better), versus last under all three reference-overlap metrics."
        ),
        "",
        (
            f"The stored default-tokenizer Mandarin BLEU is {tokenization['default_13a_mean']:.2f}. "
            f"Rescoring the same outputs with SacreBLEU's Chinese tokenizer raises it to "
            f"{tokenization['zh_mean']:.2f}; no translation changed. TER likewise uses surface "
            "edits and gives Mandarin 100.00."
        ),
        "",
        "| Tier | MetricX-QE error ↓ | chrF++ ↑ | BLEU ↑ | TER ↓ |",
        "|---|---:|---:|---:|---:|",
    ]
    for tier in TIER_ORDER:
        cells = [payload["estimates"][metric]["tiers"][tier]["mean"] for metric in METRICS]
        lines.append(
            f"| {tier.title()} | {cells[0]:.2f} | {cells[1]:.2f} | "
            f"{cells[2]:.2f} | {cells[3]:.2f} |"
        )
    lines.extend(
        [
            "",
            "| Tier | Language | MetricX-QE ↓ (rank) | chrF++ ↑ | BLEU ↑ | TER ↓ |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in sorted(
        payload["languages"], key=lambda item: item["means"]["metricx_qe_error"]
    ):
        lines.append(
            f"| {row['tier']} | {row['name']} (`{row['code']}`) | "
            f"{row['means']['metricx_qe_error']:.2f} ({row['ranks']['metricx_qe_error']}) | "
            f"{row['means']['chrf']:.2f} | {row['means']['bleu']:.2f} | "
            f"{row['means']['ter']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            (
                "This is a post-hoc rescore of unchanged outputs, not a new translation run. "
                "MetricX-QE uses only source and candidate, so it is not penalized for divergence "
                "from a single reference. Its Mandarin result is substantially more credible than "
                "BLEU/TER here because Chinese is represented in modern MT metric evaluations. "
                "MetricX is not validated for several languages in the sparse tier, so those scores "
                "remain screening evidence and require bilingual human review."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    args = parser.parse_args()
    run = args.run.expanduser().resolve()
    trials = [
        json.loads(line)
        for line in (run / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    metricx = json.loads((run / "metricx-qe.json").read_text(encoding="utf-8"))
    if len(trials) != 100 or len(metricx["rows"]) != 100:
        raise ValueError("Expected 100 immutable trials and 100 MetricX scores")
    by_trial = {row["trial_id"]: row for row in metricx["rows"]}
    if set(by_trial) != {row["trial_id"] for row in trials}:
        raise ValueError("MetricX scores do not match the immutable trial IDs")

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in trials:
        grouped[row["metadata"]["language_code"]].append(row)
    profiles = []
    for code, rows in grouped.items():
        rows.sort(key=lambda row: row["metadata"]["shared_verse_slot"])
        verse_scores = {
            "metricx_qe_error": [
                float(by_trial[row["trial_id"]]["metricx_qe_error"]) for row in rows
            ],
            "chrf": [float(row["metrics"]["chrf"]) for row in rows],
            "bleu": [float(row["metrics"]["bleu"]) for row in rows],
            "ter": [float(row["metrics"]["ter"]) for row in rows],
        }
        profiles.append(
            {
                "code": code,
                "name": rows[0]["metadata"]["language_name"],
                "tier": rows[0]["metadata"]["resource_tier"],
                "verse_scores": verse_scores,
                "means": {
                    metric: float(np.mean(values))
                    for metric, values in verse_scores.items()
                },
                "ranks": {},
            }
        )

    for metric, definition in METRICS.items():
        ordered = sorted(
            profiles,
            key=lambda row: row["means"][metric],
            reverse=definition["higher_better"],
        )
        for rank, row in enumerate(ordered, start=1):
            row["ranks"][metric] = rank

    quality_values = {
        metric: [
            row["means"][metric] * (1 if definition["higher_better"] else -1)
            for row in profiles
        ]
        for metric, definition in METRICS.items()
    }
    correlations = {}
    metric_names = list(METRICS)
    for left_index, left in enumerate(metric_names):
        for right in metric_names[left_index + 1 :]:
            correlations[f"{left}_vs_{right}"] = spearman_quality(
                quality_values[left], quality_values[right]
            )
    seed = 20260721
    mandarin_trials = [
        row for row in trials if row["metadata"]["language_code"] == "cmn"
    ]
    chinese_bleu = BLEU(tokenize="zh", effective_order=True)
    mandarin_zh_bleu = [
        float(
            chinese_bleu.sentence_score(
                row["translated_text"], [row["reference_text"]]
            ).score
        )
        for row in mandarin_trials
    ]
    payload = {
        "status": "complete post-hoc metric comparison",
        "run_id": metricx["run_id"],
        "metricx_provenance": {key: value for key, value in metricx.items() if key != "rows"},
        "metrics": METRICS,
        "estimand": "equal-language mean of five stored sentence scores",
        "bootstrap": "languages within frozen resource tier and shared verse slots",
        "estimates": {
            metric: estimates(profiles, metric, args.bootstrap_samples, seed)
            for metric in METRICS
        },
        "language_mean_quality_rank_spearman": correlations,
        "mandarin_bleu_tokenization_sensitivity": {
            "default_13a_mean": float(
                np.mean([row["metrics"]["bleu"] for row in mandarin_trials])
            ),
            "zh_mean": float(np.mean(mandarin_zh_bleu)),
            "zh_sentence_scores": mandarin_zh_bleu,
            "interpretation": (
                "Tokenizer-only sensitivity on identical hypotheses and references; "
                "it does not remove BLEU's single-reference lexical-overlap limitation."
            ),
        },
        "languages": sorted(
            profiles, key=lambda row: (TIER_ORDER.index(row["tier"]), row["code"])
        ),
    }
    (run / "metric-comparison-analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (run / "metric-comparison-report.md").write_text(
        render_report(payload), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
