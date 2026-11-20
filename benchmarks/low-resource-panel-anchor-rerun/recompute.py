#!/usr/bin/env python3
"""Recompute the panel leaderboard with fixed-budget anchors and new models.

Usage: recompute.py --stored RUN... --rerun ANCHOR_RUN [--add RUN...] --out DIR
Stored rows for (arm, unit) present in the anchor re-run are replaced; --add
runs contribute new arms. Prompt hashes must match the stored unit's hash.
Reports equal-language-weighted chrF++ with a hierarchical bootstrap
(languages, then verses), matching the panel analyses.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 20260720
SAMPLES = 20_000


def load(run: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (run / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]


def ci(by_language: dict[str, list[float]]) -> tuple[float, float, float]:
    languages = sorted(by_language)
    rng = np.random.default_rng(SEED)
    boot = np.empty(SAMPLES)
    for i in range(SAMPLES):
        picks = rng.integers(0, len(languages), len(languages))
        boot[i] = np.mean(
            [
                np.mean(rng.choice(by_language[languages[j]], len(by_language[languages[j]])))
                for j in picks
            ]
        )
    mean = float(np.mean([np.mean(by_language[lang]) for lang in languages]))
    low, high = np.percentile(boot, [2.5, 97.5])
    return mean, float(low), float(high)


def cells(rows: list[dict], *, anchors_only: bool) -> dict:
    grouped: dict[tuple[str, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    fails: dict[tuple[str, int], int] = defaultdict(int)
    for row in rows:
        meta = row["metadata"]
        if anchors_only and not meta.get("anchor_for_context_curve"):
            continue
        key = (row["arm"], int(meta["retrieved_example_count"]))
        grouped[key][meta["language_code"]].append(float(row["metrics"]["chrf"]))
        fails[key] += bool(row["completion"]["error"])
    return {key: (ci(value), fails[key], sum(map(len, value.values()))) for key, value in grouped.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stored", type=Path, nargs="+", required=True)
    parser.add_argument("--rerun", type=Path, required=True)
    parser.add_argument("--add", type=Path, nargs="*", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    stored = [row for run in args.stored for row in load(run)]
    hashes = {row["unit_id"]: row["prompt_hash"] for row in stored}
    rerun = load(args.rerun)
    added = [row for run in args.add for row in load(run)]
    for row in rerun + added:
        if hashes[row["unit_id"]] != row["prompt_hash"]:
            raise ValueError(f"Prompt changed for {row['trial_id']}")
    replaced = {(row["arm"], row["unit_id"]) for row in rerun}
    fixed = [row for row in stored if (row["arm"], row["unit_id"]) not in replaced] + rerun + added
    old = stored + added

    before, after = cells(old, anchors_only=True), cells(fixed, anchors_only=True)
    ten = cells(fixed, anchors_only=False)
    arms = sorted({arm for arm, _ in ten}, key=lambda arm: -ten[(arm, 10)][0][0])
    lines = ["# Leaderboard with fixed-budget anchors", "", "## Ten approved examples (24 calls per model)", "",
             "| Rank | Arm | chrF++ | 95% CI | Failures | Cost (24 calls) |", "|---:|---|---:|---|---:|---:|"]
    for rank, arm in enumerate(arms, 1):
        (mean, low, high), failures, n = ten[(arm, 10)]
        cost = sum(float(r["completion"].get("cost") or 0) for r in fixed
                   if r["arm"] == arm and r["metadata"]["retrieved_example_count"] == 10)
        lines.append(f"| {rank} | {arm} | {mean:.2f} | [{low:.2f}, {high:.2f}] | {failures}/{n} | ${cost:.4f} |")
    lines += ["", "## Anchor context curve (8 anchors per cell): before -> after fix", "",
              "| Arm | k=0 | k=3 | k=10 | anchor failures before -> after |", "|---|---|---|---|---|"]
    for arm in arms:
        parts = []
        for count in (0, 3, 10):
            b, a = before[(arm, count)], after[(arm, count)]
            parts.append(f"{b[0][0]:.2f} -> {a[0][0]:.2f}" if abs(b[0][0] - a[0][0]) > 1e-9 else f"{a[0][0]:.2f}")
        fb = sum(before[(arm, c)][1] for c in (0, 3, 10))
        fa = sum(after[(arm, c)][1] for c in (0, 3, 10))
        lines.append(f"| {arm} | {' | '.join(parts)} | {fb} -> {fa} |")
    report = "\n".join(lines) + "\n"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "leaderboard-fixed-anchors.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
