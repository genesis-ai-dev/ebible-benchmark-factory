#!/usr/bin/env python3
"""Plot prompted and staged-agent outcomes for Luna and Terra."""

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
    parser.add_argument("luna_analysis", type=Path)
    parser.add_argument("terra_analysis", type=Path)
    parser.add_argument("interaction", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "docs" / "terra-luna-agent-interaction.svg",
    )
    args = parser.parse_args()
    luna = json.loads(args.luna_analysis.read_text(encoding="utf-8"))
    terra = json.loads(args.terra_analysis.read_text(encoding="utf-8"))
    comparison = json.loads(args.interaction.read_text(encoding="utf-8"))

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
        1, 2, figsize=(12, 6.1), gridspec_kw={"width_ratios": [1.05, 0.95]}
    )
    figure.patch.set_facecolor("white")
    for axis in (means, effects):
        axis.set_facecolor("white")

    models = (("Luna", luna), ("Terra", terra))
    x = np.arange(2)
    width = 0.34
    prompted = [row["cells"][row["raw_arm"]]["macro_mean_chrf"] for _, row in models]
    agent = [row["cells"][row["agent_arm"]]["macro_mean_chrf"] for _, row in models]
    prompted_bars = means.bar(
        x - width / 2, prompted, width, label="Prompted top 10", color="#94A3B8"
    )
    agent_bars = means.bar(
        x + width / 2, agent, width, label="Top 10 + staged agent", color="#F97316"
    )
    for bars in (prompted_bars, agent_bars):
        for bar in bars:
            means.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.55,
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
                color="#0F172A",
            )
    means.set_xticks(x, [name for name, _ in models])
    means.set_ylim(0, 57)
    means.set_ylabel("Equal-language mean chrF++")
    means.set_title("Same 36 translations", fontweight="bold", pad=10)
    means.grid(axis="y", color="#E2E8F0", linewidth=1)
    means.set_axisbelow(True)
    means.legend(frameon=False, loc="lower center", ncol=1)
    means.spines["left"].set_color("#CBD5E1")
    means.spines["bottom"].set_color("#CBD5E1")

    interaction = comparison["model_by_harness_interaction"]
    rows = [
        ("Luna agent gain", luna["primary_effect"], "#8B5CF6"),
        ("Terra agent gain", terra["primary_effect"], "#F97316"),
        ("Terra − Luna gain", interaction, "#334155"),
    ]
    positions = np.arange(len(rows))
    effects.axvline(0, color="#111827", linewidth=1.2)
    for position, (_, effect, color) in zip(positions, rows):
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
            high + 0.3,
            position,
            f"{mean:+.2f}",
            va="center",
            fontsize=10,
            color="#0F172A",
        )
    effects.set_yticks(positions, [label for label, _, _ in rows])
    effects.invert_yaxis()
    effects.set_xlim(-8, 8)
    effects.set_xlabel("chrF++ difference (95% interval)")
    effects.set_title("No evidence Terra benefits more", fontweight="bold", pad=10)
    effects.grid(axis="x", color="#E2E8F0", linewidth=1)
    effects.set_axisbelow(True)
    effects.spines["left"].set_color("#CBD5E1")
    effects.spines["bottom"].set_color("#CBD5E1")

    figure.suptitle(
        "Terra did not show a larger agentic translation gain",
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
        "Same panel · same top 10 · same staged research harness · reasoning disabled",
        ha="left",
        fontsize=10.5,
        color="#475569",
    )
    figure.text(
        0.5,
        0.025,
        "Intervals use paired hierarchical bootstrap over 12 languages and 3 verses per language. chrF++ is reference agreement, not bilingual acceptance.",
        ha="center",
        fontsize=9,
        color="#64748B",
    )
    figure.subplots_adjust(
        left=0.075, right=0.98, top=0.83, bottom=0.17, wspace=0.4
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
        accessibility = (
            '\n <title id="title">Luna and Terra staged-agent comparison</title>'
            '\n <desc id="description">Prompted Luna scores 49.91 and its staged '
            "agent scores 51.70, a gain of 1.80. Prompted Terra scores 51.54 and "
            "its staged agent scores 51.70, a gain of 0.16. Terra's agent gain "
            "minus Luna's is minus 1.64, with a 95 percent interval from minus "
            "6.46 to plus 2.66.</desc>"
        )
        svg = svg[:root_end] + accessibility + svg[root_end:]
        svg = "\n".join(line.rstrip() for line in svg.splitlines()) + "\n"
        args.output.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
