#!/usr/bin/env python3
"""Render the preloaded, staged-agent follow-up."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("analysis", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "docs" / "luna-preloaded-staged-agent.svg",
    )
    args = parser.parse_args()
    result = json.loads(args.analysis.read_text(encoding="utf-8"))
    model_label = result.get("model_label", "GPT-5.6 Luna")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    figure, (means, effects) = plt.subplots(
        1, 2, figsize=(12, 6.25), gridspec_kw={"width_ratios": [0.82, 1.18]}
    )
    figure.patch.set_facecolor("white")
    for axis in (means, effects):
        axis.set_facecolor("white")

    prompted = result["cells"][result["raw_arm"]]["macro_mean_chrf"]
    agent = result["cells"][result["agent_arm"]]["macro_mean_chrf"]
    bars = means.bar(
        [0, 1], [prompted, agent], color=["#94A3B8", "#F97316"], width=0.62
    )
    for bar, value in zip(bars, (prompted, agent)):
        means.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.8,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=17,
            fontweight="bold",
            color="#0F172A",
        )
    means.set_xticks(
        [0, 1],
        [
            f"Prompted {model_label}\nfull-corpus top 10",
            f"{model_label} agent\ntop 10 + staged research",
        ],
    )
    means.set_ylim(0, 58)
    means.set_ylabel("Equal-language mean chrF++")
    means.set_title("Fresh 12-language panel", fontweight="bold", pad=10)
    means.grid(axis="y", color="#E2E8F0", linewidth=1)
    means.set_axisbelow(True)
    means.spines["left"].set_color("#CBD5E1")
    means.spines["bottom"].set_color("#CBD5E1")

    rows = [
        ("All languages", result["primary_effect"], 12, "#334155"),
        ("Sparse", result["tier_effects"]["sparse"], 8, "#F97316"),
        ("Moderate*", result["tier_effects"]["moderate"], 2, "#F59E0B"),
        ("Broad*", result["tier_effects"]["broad"], 2, "#8B5CF6"),
    ]
    positions = np.arange(len(rows))
    effects.axvline(0, color="#111827", linewidth=1.2)
    effects.axvline(2, color="#94A3B8", linewidth=1.1, linestyle="--")
    for position, (_, effect, _, color) in zip(positions, rows):
        mean = effect["mean_difference"]
        low = effect["ci_low"]
        high = effect["ci_high"]
        effects.errorbar(
            mean,
            position,
            xerr=[[mean - low], [high - mean]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=2.4,
            capsize=4,
            markersize=7,
        )
        effects.text(
            high + 0.45,
            position,
            f"{mean:+.2f}",
            va="center",
            fontsize=10,
            color="#0F172A",
        )
    effects.set_yticks(
        positions, [f"{label}  (n={count})" for label, _, count, _ in rows]
    )
    effects.invert_yaxis()
    effects.set_xlim(-12, 21)
    effects.set_xlabel("Staged agent − prompted chrF++ (95% interval)")
    effect_title = (
        "Promising, not confirmed"
        if result["primary_effect"]["mean_difference"] >= 1.0
        else "No measurable overall gain"
    )
    effects.set_title(effect_title, fontweight="bold", pad=10)
    effects.grid(axis="x", color="#E2E8F0", linewidth=1)
    effects.set_axisbelow(True)
    effects.spines["left"].set_color("#CBD5E1")
    effects.spines["bottom"].set_color("#CBD5E1")

    figure.suptitle(
        f"Giving {model_label} the top 10 first, then forcing research",
        x=0.075,
        y=0.985,
        ha="left",
        fontsize=16,
        fontweight="bold",
        color="#0F172A",
    )
    figure.text(
        0.075,
        0.925,
        "Same model · same masked full corpus · 36 translations · every agent completed gated tool-based research",
        ha="left",
        fontsize=10.5,
        color="#475569",
    )
    figure.text(
        0.5,
        0.025,
        "Dashed line: +2 target. * Moderate and broad estimates are descriptive (two languages each). chrF++ is reference agreement, not bilingual acceptance.",
        ha="center",
        fontsize=9,
        color="#64748B",
    )
    figure.subplots_adjust(
        left=0.075, right=0.98, top=0.83, bottom=0.17, wspace=0.38
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.casefold() == ".svg":
        figure.savefig(
            args.output, format="svg", facecolor="white", metadata={"Date": None}
        )
    else:
        figure.savefig(args.output, dpi=180, facecolor="white")
    plt.close(figure)

    if args.output.suffix.casefold() == ".svg":
        svg = args.output.read_text(encoding="utf-8")
        svg = svg.replace(
            "<svg ", '<svg role="img" aria-labelledby="title description" ', 1
        )
        root_end = svg.index(">", svg.index("<svg")) + 1
        primary = result["primary_effect"]
        sparse = result["tier_effects"]["sparse"]
        accessibility = (
            f'\n <title id="title">Preloaded staged {model_label} agent follow-up</title>'
            f'\n <desc id="description">Prompted {model_label} scores {prompted:.2f} '
            f"chrF and the preloaded staged agent scores {agent:.2f}. The overall "
            f"agent effect is {primary['mean_difference']:+.2f} with a 95 percent "
            f"interval from {primary['ci_low']:+.2f} to {primary['ci_high']:+.2f}. "
            f"The sparse-language effect is {sparse['mean_difference']:+.2f} with "
            f"an interval from {sparse['ci_low']:+.2f} to {sparse['ci_high']:+.2f}."
            "</desc>"
        )
        svg = svg[:root_end] + accessibility + svg[root_end:]
        svg = "\n".join(line.rstrip() for line in svg.splitlines()) + "\n"
        args.output.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
