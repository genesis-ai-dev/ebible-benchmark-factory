#!/usr/bin/env python3
"""Render the explore-before-translating result from saved analyses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABELS = {
    "retrieval_replay": "Raw Luna\nfull-corpus top 10",
    "standard_project": "Standard\nproject instruction",
    "deliberate_exploration": "Explore-before-\ntranslating",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("primary_analysis", type=Path)
    parser.add_argument("diagnostic_analysis", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    primary = json.loads(args.primary_analysis.read_text(encoding="utf-8"))
    diagnostic = json.loads(args.diagnostic_analysis.read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    figure, (quality, effects) = plt.subplots(
        1,
        2,
        figsize=(12, 6.35),
        gridspec_kw={"width_ratios": [0.93, 1.07]},
    )

    arms = ["retrieval_replay", "standard_project", "deliberate_exploration"]
    values = [diagnostic["cells"][arm]["macro_mean_chrf"] for arm in arms]
    positions = np.arange(len(arms))
    colors = ["#94A3B8", "#60A5FA", "#10B981"]
    bars = quality.bar(positions, values, color=colors, width=0.64)
    for bar, value in zip(bars, values):
        quality.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.75,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    for arm in ("standard_project", "deliberate_exploration"):
        position = arms.index(arm)
        value = primary["cells"][arm]["macro_mean_chrf"]
        quality.scatter(
            [position],
            [value],
            marker="X",
            s=82,
            color="#DC2626",
            edgecolor="white",
            linewidth=0.7,
            zorder=5,
            label="Primary ITT (one failed session per arm)"
            if arm == "standard_project"
            else None,
        )
        quality.text(position, value - 2.7, f"{value:.2f}", ha="center", fontsize=8.2)
    quality.set_title("Equal-language mean chrF++")
    quality.set_xticks(positions, [LABELS[arm] for arm in arms], fontsize=9)
    quality.set_ylim(0, 53)
    quality.set_ylabel("chrF++ (higher is better)")
    quality.grid(axis="y", alpha=0.22)
    quality.legend(loc="upper left", frameon=False, fontsize=8)
    quality.text(
        0,
        -0.20,
        "Bars are the one-time exact failure-replacement diagnostic.\n"
        "Red X marks preserve the preregistered intent-to-treat result.",
        transform=quality.transAxes,
        fontsize=8.5,
        color="#475569",
        va="top",
    )

    contrasts = [
        (
            diagnostic["effects"]["deliberate_minus_standard"],
            "Explore − standard\n(post-hoc repaired panel)",
            "#10B981",
        ),
        (
            diagnostic["effects"]["deliberate_minus_replay"],
            "Explore − raw replay\n(post-hoc repaired panel)",
            "#2563EB",
        ),
        (
            primary["successful_session_sensitivity"],
            "Explore − standard\n(6 successful language pairs)",
            "#F59E0B",
        ),
    ]
    y = np.arange(len(contrasts))
    effects.axvline(0, color="#111827", linewidth=1)
    effects.axvline(2, color="#94A3B8", linewidth=1, linestyle="--")
    for y_position, (effect, _, color) in zip(y, contrasts):
        mean = effect["mean_difference"]
        low = effect["ci_low"]
        high = effect["ci_high"]
        effects.errorbar(
            mean,
            y_position,
            xerr=[[mean - low], [high - mean]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=2.2,
            capsize=4,
            markersize=7,
        )
        effects.text(high + 0.45, y_position, f"{mean:+.2f}", va="center", fontsize=9)
    effects.set_yticks(y, [label for _, label, _ in contrasts])
    effects.invert_yaxis()
    effects.set_xlim(-4.5, 23)
    effects.set_xlabel("Paired chrF++ difference (95% interval)")
    effects.set_title("Promising effect, not yet confirmed")
    effects.grid(axis="x", alpha=0.22)
    effects.text(
        2.25,
        0.50,
        "+2 practical threshold",
        transform=effects.get_xaxis_transform(),
        rotation=90,
        ha="center",
        va="center",
        color="#64748B",
        fontsize=8,
    )
    operations = diagnostic["operations"]
    standard = operations["standard_project"]
    deliberate = operations["deliberate_exploration"]
    effects.text(
        0,
        -0.20,
        f"The stricter instruction changed behavior: {deliberate['mean_completed_tool_calls']:.1f} vs "
        f"{standard['mean_completed_tool_calls']:.1f} tools and {deliberate['mean_elapsed_seconds']:.1f}s vs "
        f"{standard['mean_elapsed_seconds']:.1f}s.\n"
        "Fresh verses and bilingual review are needed before treating this as a win.",
        transform=effects.transAxes,
        fontsize=8.5,
        color="#475569",
        va="top",
    )

    figure.suptitle(
        "Explore-before-translating changed Luna's behavior—and may improve quality",
        fontsize=15,
        fontweight="bold",
        y=0.99,
    )
    figure.subplots_adjust(left=0.075, right=0.98, top=0.83, bottom=0.26, wspace=0.40)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.casefold() == ".svg":
        figure.savefig(args.output, format="svg", metadata={"Date": None})
    else:
        figure.savefig(args.output, dpi=180)
    plt.close(figure)

    if args.output.suffix.casefold() == ".svg":
        svg = args.output.read_text(encoding="utf-8")
        svg = svg.replace(
            "<svg ",
            '<svg role="img" aria-labelledby="title description" ',
            1,
        )
        root_end = svg.index(">", svg.index("<svg")) + 1
        accessibility = (
            '\n <title id="title">Explore-before-translating benchmark result</title>'
            '\n <desc id="description">The repaired-panel diagnostic scores raw Luna '
            "42.81, the standard project instruction 39.55, and deliberate exploration "
            "46.45 chrF. Deliberate exploration minus standard is plus 6.90 with a "
            "95 percent interval from minus 0.69 to plus 15.81.</desc>"
        )
        svg = svg[:root_end] + accessibility + svg[root_end:]
        svg = "\n".join(line.rstrip() for line in svg.splitlines()) + "\n"
        args.output.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
