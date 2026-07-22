#!/usr/bin/env python3
"""Render the agent-harness result and its retrieval-replay decomposition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABELS = {
    "luna56": "Raw Luna\nstored retrieval",
    "codex_static": "Codex static\nstored retrieval",
    "retrieval_replay": "Raw Luna\nfull-corpus retrieval",
    "codex_project": "Codex project\nfull corpus + tools",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("primary_analysis", type=Path)
    parser.add_argument("replay_analysis", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    primary = json.loads(args.primary_analysis.read_text(encoding="utf-8"))
    replay = json.loads(args.replay_analysis.read_text(encoding="utf-8"))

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
        figsize=(12, 6.3),
        gridspec_kw={"width_ratios": [1.05, 1]},
    )
    arms = ["luna56", "codex_static", "retrieval_replay", "codex_project"]
    colors = ["#475569", "#60A5FA", "#A7F3D0", "#10B981"]
    values = [replay["cells"][arm]["macro_mean_chrf"] for arm in arms]
    positions = np.arange(len(arms))
    bars = quality.bar(positions, values, color=colors, width=0.68)
    for bar, value in zip(bars, values):
        quality.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.8,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    for arm in ("codex_static", "codex_project"):
        position = arms.index(arm)
        value = primary["cells"][arm]["macro_mean_chrf"]
        quality.scatter(
            [position],
            [value],
            marker="X",
            s=76,
            color="#DC2626",
            edgecolor="white",
            linewidth=0.7,
            zorder=5,
            label="Primary ITT (one unrelated session)" if arm == "codex_static" else None,
        )
    quality.set_title("Equal-language mean chrF++")
    quality.set_xticks(positions, [LABELS[arm] for arm in arms], fontsize=9)
    quality.set_ylim(0, 50)
    quality.set_ylabel("chrF++ (higher is better)")
    quality.grid(axis="y", alpha=0.22)
    quality.legend(loc="upper left", frameon=False, fontsize=8)
    quality.text(
        0,
        -0.20,
        "Bars use the one-time failure-replacement diagnostic.\n"
        "Red X marks preserve the preregistered intent-to-treat result.",
        transform=quality.transAxes,
        fontsize=8.5,
        color="#475569",
        va="top",
    )

    contrasts = [
        ("static_minus_raw_luna", "Static harness − raw Luna\n(same stored examples)"),
        ("replay_minus_raw_luna", "Full-corpus examples − stored examples\n(raw Luna)"),
        ("project_minus_replay", "Project agent − raw replay\n(full-corpus examples)"),
        ("project_minus_static", "Project − static\n(total bundled contrast)"),
    ]
    y = np.arange(len(contrasts))
    means = np.array([replay["effects"][key]["mean_difference"] for key, _ in contrasts])
    lows = np.array([replay["effects"][key]["ci_low"] for key, _ in contrasts])
    highs = np.array([replay["effects"][key]["ci_high"] for key, _ in contrasts])
    effect_colors = ["#64748B", "#10B981", "#64748B", "#2563EB"]
    effects.axvline(0, color="#111827", linewidth=1)
    for y_position, mean, low, high, color in zip(y, means, lows, highs, effect_colors):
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
    effects.set_yticks(y, [label for _, label in contrasts])
    effects.invert_yaxis()
    effects.set_xlim(-9, 20)
    effects.set_xlabel("Paired chrF++ difference (95% interval)")
    effects.set_title("Decomposing the apparent project gain")
    effects.grid(axis="x", alpha=0.22)
    effects.text(
        0,
        -0.24,
        "Raw Luna recovered nearly all of the project gain when given the\n"
        "same full-corpus retrieval. No residual harness gain resolved.",
        transform=effects.transAxes,
        fontsize=8.5,
        color="#475569",
        va="top",
    )

    figure.suptitle(
        "Agentic translation: better retrieval explains the observed gain",
        fontsize=15,
        fontweight="bold",
        y=0.99,
    )
    figure.subplots_adjust(left=0.08, right=0.98, top=0.84, bottom=0.25, wspace=0.38)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.casefold() == ".svg":
        figure.savefig(args.output, format="svg", metadata={"Date": None})
    else:
        figure.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
