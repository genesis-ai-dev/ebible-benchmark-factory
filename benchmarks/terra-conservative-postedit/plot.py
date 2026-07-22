#!/usr/bin/env python3
"""Plot the conservative post-edit identity result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from design import AGENT_ARM, BASELINE_ARM, REVIEW_ARM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("analysis", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.analysis.read_text(encoding="utf-8"))
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    figure, (quality, behavior) = plt.subplots(
        1, 2, figsize=(11.8, 5.9), gridspec_kw={"width_ratios": [1.2, 0.8]}
    )
    figure.patch.set_facecolor("white")
    arms = [BASELINE_ARM, REVIEW_ARM, AGENT_ARM]
    labels = ["Original\ndraft", "No-tools\nreview", "Agent + corpus\nreview"]
    values = [result["cells"][arm]["macro_mean_chrf"] for arm in arms]
    bars = quality.bar(
        np.arange(3), values, width=0.65, color=["#94A3B8", "#38BDF8", "#F97316"]
    )
    for bar, value in zip(bars, values):
        quality.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.7,
            f"{value:.2f}",
            ha="center",
            fontsize=16,
            fontweight="bold",
            color="#0F172A",
        )
    quality.set_xticks(np.arange(3), labels)
    quality.set_ylim(0, 57)
    quality.set_ylabel("Equal-language mean chrF++")
    quality.set_title("All three systems were identical", fontweight="bold", pad=10)
    quality.grid(axis="y", color="#E2E8F0")
    quality.set_axisbelow(True)

    systems = ["No-tools review", "Agent + corpus"]
    retained = [
        result["change_behavior"][REVIEW_ARM]["retained"],
        result["change_behavior"][AGENT_ARM]["retained"],
    ]
    changed = [
        result["change_behavior"][REVIEW_ARM]["changed"],
        result["change_behavior"][AGENT_ARM]["changed"],
    ]
    y = np.arange(2)
    behavior.barh(y, retained, color="#CBD5E1", label="Kept byte-for-byte")
    behavior.barh(y, changed, left=retained, color="#F97316", label="Changed")
    for position, keep, change in zip(y, retained, changed):
        behavior.text(
            keep / 2,
            position,
            f"{keep}/36 kept",
            va="center",
            ha="center",
            fontsize=13,
            fontweight="bold",
            color="#0F172A",
        )
        behavior.text(36.8, position, f"{change} changed", va="center", color="#475569")
    behavior.set_yticks(y, systems)
    behavior.invert_yaxis()
    behavior.set_xlim(0, 44)
    behavior.set_xlabel("Translations")
    behavior.set_title("Conservatism became inaction", fontweight="bold", pad=10)
    behavior.grid(axis="x", color="#E2E8F0")
    behavior.set_axisbelow(True)

    figure.suptitle(
        "Draft-aware prompting prevented regressions—and prevented every revision",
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
        "Same 36 frozen Terra drafts · exact top 10 · reasoning disabled",
        ha="left",
        color="#475569",
        fontsize=10.5,
    )
    figure.text(
        0.5,
        0.025,
        "Exploratory same-panel prompt test. chrF++ is reference agreement, not bilingual acceptance.",
        ha="center",
        color="#64748B",
        fontsize=9,
    )
    figure.subplots_adjust(left=0.075, right=0.96, top=0.82, bottom=0.17, wspace=0.42)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.casefold() == ".svg":
        figure.savefig(args.output, format="svg", facecolor="white", metadata={"Date": None})
    else:
        figure.savefig(args.output, dpi=180, facecolor="white")
    plt.close(figure)

    if args.output.suffix.casefold() == ".svg":
        svg = args.output.read_text(encoding="utf-8")
        svg = svg.replace("<svg ", '<svg role="img" aria-labelledby="title description" ', 1)
        root_end = svg.index(">", svg.index("<svg")) + 1
        accessibility = (
            '\n <title id="title">Conservative Terra post-edit result</title>'
            '\n <desc id="description">The original draft, no-tools review, and '
            "agent corpus review all score 51.54 chrF. Both reviewers retain all "
            "36 drafts byte-for-byte and change zero translations.</desc>"
        )
        svg = svg[:root_end] + accessibility + svg[root_end:]
        svg = "\n".join(line.rstrip() for line in svg.splitlines()) + "\n"
        args.output.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
