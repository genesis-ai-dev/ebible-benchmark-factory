#!/usr/bin/env python3
"""Analyze the 20-language x 5-verse confirmation panel.

Usage: analyze.py RUN_DIR [RUN_DIR...] --out DIR
Joins arms from runs with identical prompts per unit, then reports
equal-language-weighted chrF++ (hierarchical bootstrap: languages, then
verses), paired differences vs GPT-5.6 Luna and pairwise, latency and cost.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

PANEL = Path(__file__).resolve().parent.parent / "low-resource-panel" / "analyze.py"
SPEC = importlib.util.spec_from_file_location("panel_analysis", PANEL)
assert SPEC is not None and SPEC.loader is not None
ANALYSIS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYSIS)

BASELINE = "luna56"
SAMPLES = 20_000
SEED = 20261008


def absolute(rows: list[dict], arm: str) -> tuple[float, float, float]:
    by_language: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["arm"] == arm:
            by_language[row["metadata"]["language_code"]].append(float(row["metrics"]["chrf"]))
    languages = sorted(by_language)
    rng = np.random.default_rng(SEED)
    boot = np.empty(SAMPLES)
    for i in range(SAMPLES):
        picks = rng.integers(0, len(languages), len(languages))
        boot[i] = np.mean(
            [np.mean(rng.choice(by_language[languages[j]], len(by_language[languages[j]]))) for j in picks]
        )
    mean = float(np.mean([np.mean(by_language[lang]) for lang in languages]))
    low, high = np.percentile(boot, [2.5, 97.5])
    return mean, float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for run in args.runs
        for line in (run / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    hashes: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        hashes[row["unit_id"]].add(row["prompt_hash"])
    if len(hashes) != 100 or any(len(value) != 1 for value in hashes.values()):
        raise ValueError("Every unit must have exactly one prompt across all arms")
    arms = sorted({row["arm"] for row in rows})
    counts = Counter(row["arm"] for row in rows)
    if set(counts.values()) != {100}:
        raise ValueError(f"Each arm needs 100 rows: {counts}")

    summary = {}
    for arm in arms:
        arm_rows = [row for row in rows if row["arm"] == arm]
        latency = sorted(float(row["completion"]["latency_ms"]) for row in arm_rows)
        mean, low, high = absolute(rows, arm)
        summary[arm] = {
            "label": arm_rows[0]["metadata"]["model_label"],
            "model": arm_rows[0]["model"],
            "reasoning_effort": arm_rows[0]["reasoning_effort"],
            "temperature": arm_rows[0]["temperature"],
            "chrf": mean,
            "ci": [low, high],
            "failures": sum(bool(row["completion"]["error"]) for row in arm_rows),
            "cost_per_100_verses_usd": sum(float(row["completion"]["cost"] or 0) for row in arm_rows),
            "latency_median_ms": statistics.median(latency),
            "latency_p90_ms": statistics.quantiles(latency, n=10)[8],
            "reasoning_tokens": sum(int(row["completion"]["reasoning_tokens"]) for row in arm_rows),
            "providers": dict(Counter(row["completion"]["provider"] or "<missing>" for row in arm_rows)),
        }
    contrasts = {}
    for left, right in combinations(sorted(arms, key=lambda arm: -summary[arm]["chrf"]), 2):
        effect = ANALYSIS.hierarchical_effect(
            rows, left, right, samples=SAMPLES, seed=SEED, practical_margin=2.0
        )
        contrasts[f"{left} - {right}"] = {
            "mean": effect["mean_difference"],
            "ci": [effect["ci_low"], effect["ci_high"]],
        }
    tiers: dict[str, dict[str, float]] = defaultdict(dict)
    for arm in arms:
        by_tier: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for row in rows:
            if row["arm"] == arm:
                by_tier[row["metadata"]["resource_tier"]][row["metadata"]["language_code"]].append(
                    float(row["metrics"]["chrf"])
                )
        for tier, languages in by_tier.items():
            tiers[tier][arm] = float(np.mean([np.mean(v) for v in languages.values()]))

    ranked = sorted(arms, key=lambda arm: -summary[arm]["chrf"])
    lines = [
        "# Confirmation panel: 20 languages x 5 held-out verses, 10 examples, temperature 0",
        "",
        "| Rank | Model | chrF++ | 95% CI | Failures | Cost / 100 verses | Latency median | p90 |",
        "|---:|---|---:|---|---:|---:|---:|---:|",
    ]
    for rank, arm in enumerate(ranked, 1):
        item = summary[arm]
        lines.append(
            f"| {rank} | {item['label']} | {item['chrf']:.2f} | [{item['ci'][0]:.2f}, {item['ci'][1]:.2f}] "
            f"| {item['failures']}/100 | ${item['cost_per_100_verses_usd']:.3f} "
            f"| {item['latency_median_ms'] / 1000:.1f} s | {item['latency_p90_ms'] / 1000:.1f} s |"
        )
    lines += ["", "## Paired differences (hierarchical bootstrap, 95% CI)", "", "| Contrast | chrF++ | 95% CI |", "|---|---:|---|"]
    for name, item in contrasts.items():
        lines.append(f"| {name} | {item['mean']:+.2f} | [{item['ci'][0]:+.2f}, {item['ci'][1]:+.2f}] |")
    lines += ["", "## By written-resource tier (equal-language mean)", "", "| Tier | " + " | ".join(ranked) + " |", "|---|" + "---:|" * len(ranked)]
    for tier in ("sparse", "moderate", "broad"):
        lines.append(f"| {tier} | " + " | ".join(f"{tiers[tier][arm]:.2f}" for arm in ranked) + " |")
    report = "\n".join(lines) + "\n"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "confirmation-report.md").write_text(report, encoding="utf-8")
    (args.out / "confirmation-analysis.json").write_text(
        json.dumps({"summary": summary, "contrasts": contrasts, "tiers": tiers}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(report)


if __name__ == "__main__":
    main()
