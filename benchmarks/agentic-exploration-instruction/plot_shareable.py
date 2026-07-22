#!/usr/bin/env python3
"""Render the simple team-facing prompted-versus-agent comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "analysis",
        nargs="?",
        type=Path,
        default=project_root
        / "benchmark_results"
        / "agentic-exploration-instruction"
        / "diagnostic-20260722T155547Z-codex-luna-exploration"
        / "replacement_sensitivity.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "docs" / "luna-prompted-vs-agent.png",
    )
    args = parser.parse_args()
    result = json.loads(args.analysis.read_text(encoding="utf-8"))

    prompted = result["cells"]["retrieval_replay"]["macro_mean_chrf"]
    agent = result["cells"]["deliberate_exploration"]["macro_mean_chrf"]
    effect = result["effects"]["deliberate_minus_replay"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 14,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    figure, axis = plt.subplots(figsize=(12, 6.75), dpi=160)
    figure.patch.set_facecolor("white")
    axis.set_facecolor("white")

    bars = axis.bar(
        [0, 1],
        [prompted, agent],
        width=0.58,
        color=["#94A3B8", "#10B981"],
    )
    for bar, value in zip(bars, [prompted, agent]):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.0,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=25,
            fontweight="bold",
            color="#0F172A",
        )

    y = max(prompted, agent) + 5.0
    axis.annotate(
        "",
        xy=(1, y),
        xytext=(0, y),
        arrowprops={"arrowstyle": "<->", "color": "#0F766E", "linewidth": 2},
    )
    axis.text(
        0.5,
        y + 0.5,
        f"Agent: {effect['mean_difference']:+.2f} chrF++",
        ha="center",
        va="bottom",
        fontsize=17,
        fontweight="bold",
        color="#0F766E",
    )

    axis.set_xticks(
        [0, 1],
        ["LUNA PROMPTED\n10 retrieved examples", "LUNA AS AN AGENT\nExplore-first workflow"],
    )
    axis.tick_params(axis="x", labelsize=14, pad=13, length=0, colors="#334155")
    axis.tick_params(axis="y", labelsize=11, colors="#64748B")
    axis.set_ylim(0, 56)
    axis.set_xlim(-0.6, 1.6)
    axis.set_ylabel("Translation quality (chrF++; higher is better)", color="#334155")
    axis.grid(axis="y", color="#E2E8F0", linewidth=1)
    axis.set_axisbelow(True)
    axis.spines["left"].set_color("#CBD5E1")
    axis.spines["bottom"].set_color("#CBD5E1")

    figure.suptitle(
        "Luna translation: prompt vs agent",
        x=0.09,
        y=0.96,
        ha="left",
        fontsize=27,
        fontweight="bold",
        color="#0F172A",
    )
    figure.text(
        0.09,
        0.885,
        "Same model and full-corpus retrieval; the agent must explore context, parallels, and concordances first.",
        ha="left",
        fontsize=13.5,
        color="#475569",
    )
    figure.text(
        0.5,
        0.027,
        "24 translations · 8 languages · equal-language mean · repaired-panel diagnostic · difference 95% CI: −0.11 to +7.47",
        ha="center",
        fontsize=10.5,
        color="#64748B",
    )
    figure.subplots_adjust(left=0.10, right=0.96, top=0.80, bottom=0.20)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.casefold() == ".svg":
        figure.savefig(args.output, format="svg", facecolor="white", metadata={"Date": None})
    else:
        figure.savefig(args.output, dpi=160, facecolor="white")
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
            '\n <title id="title">Luna prompted versus Luna as an agent</title>'
            '\n <desc id="description">Prompted Luna scores 42.81 chrF and Luna '
            "using the explore-first agent workflow scores 46.45, an observed "
            "difference of 3.64 points. The confidence interval ranges from minus "
            "0.11 to plus 7.47.</desc>"
        )
        svg = svg[:root_end] + accessibility + svg[root_end:]
        svg = "\n".join(line.rstrip() for line in svg.splitlines()) + "\n"
        args.output.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
