#!/usr/bin/env python3
"""Render the Luna self-assessment result from the saved analysis artifact."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


COLORS = {
    "aii": "#0b7285",
    "gaq": "#2f9e44",
    "kgk": "#e67700",
    "lif": "#7048e8",
    "mpj": "#c92a2a",
    "tzo": "#1971c2",
    "usa": "#d6336c",
    "wbi": "#5f3dc4",
}


def _trend(ax, x: np.ndarray, y: np.ndarray) -> None:
    slope, intercept = np.polyfit(x, y, 1)
    domain = np.asarray([float(np.min(x)), float(np.max(x))])
    ax.plot(domain, slope * domain + intercept, color="#24292f", linewidth=2.1, zorder=2)


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "analysis",
        nargs="?",
        type=Path,
        default=project_root
        / "benchmark_results"
        / "20260721T211432Z-luna-self-assessment-db6c270a"
        / "self_assessment_analysis.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "docs" / "luna-self-assessment.svg",
    )
    args = parser.parse_args()
    result = json.loads(args.analysis.read_text(encoding="utf-8"))
    rows = result["rows"]

    by_language: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_language[row["language_code"]].append(row)
    names = {row["language_code"]: row["language_name"] for row in rows}

    score = np.asarray([row["quality_score"] for row in rows], dtype=float)
    chrf = np.asarray([row["chrf"] for row in rows], dtype=float)
    score_centered = np.asarray(
        [
            row["quality_score"]
            - np.mean([item["quality_score"] for item in by_language[row["language_code"]]])
            for row in rows
        ]
    )
    chrf_centered = np.asarray(
        [
            row["chrf"]
            - np.mean([item["chrf"] for item in by_language[row["language_code"]]])
            for row in rows
        ]
    )

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Arial", "DejaVu Sans"],
            "axes.edgecolor": "#afb8c1",
            "axes.labelcolor": "#24292f",
            "axes.titlecolor": "#24292f",
            "xtick.color": "#57606a",
            "ytick.color": "#57606a",
            "text.color": "#24292f",
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.15), dpi=144)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Can Luna recognize the quality of its own translations?",
        x=0.075,
        y=0.97,
        ha="left",
        fontsize=18,
        fontweight="semibold",
    )

    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(True, color="#eaeef2", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    left, right = axes
    for code in sorted(by_language):
        group = by_language[code]
        left.scatter(
            [row["quality_score"] for row in group],
            [row["chrf"] for row in group],
            s=46,
            color=COLORS[code],
            edgecolor="white",
            linewidth=0.8,
            alpha=0.9,
            label=f"{names[code]} ({code})",
            zorder=3,
        )
    _trend(left, score, chrf)
    left.axvline(70, color="#8c959f", linestyle="--", linewidth=1.2)
    left.text(68.7, 73.5, "review flag below 70", rotation=90, ha="right", va="top", fontsize=8.5, color="#57606a")
    left.set_xlim(24, 100)
    left.set_ylim(0, 76)
    left.set_xlabel("Luna's predicted acceptance probability (0–100)", fontsize=10)
    left.set_ylabel("Held-out chrF++", fontsize=10)
    left.set_title("Across languages: useful triage signal", loc="left", fontsize=12.5, fontweight="semibold", pad=10)
    ci = result["overall_score_chrf_block_bootstrap_ci"]
    left.text(
        0.02,
        0.96,
        f"Spearman ρ = {result['overall_score_chrf_spearman']:.2f}  ·  95% CI [{ci[0]:.2f}, {ci[1]:.2f}]",
        transform=left.transAxes,
        ha="left",
        va="top",
        fontsize=9.5,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 3},
    )
    flag = result["review_flag"]
    left.text(
        0.98,
        0.04,
        f"Flagged mean {flag['flagged_mean_chrf']:.1f}  ·  Unflagged {flag['unflagged_mean_chrf']:.1f}\n"
        f"Caught {flag['flagged_bottom_quartile_rows']}/{flag['bottom_quartile_rows']} bottom-quartile outputs",
        transform=left.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        color="#57606a",
    )

    for code in sorted(by_language):
        indices = [index for index, row in enumerate(rows) if row["language_code"] == code]
        right.scatter(
            score_centered[indices],
            chrf_centered[indices],
            s=46,
            color=COLORS[code],
            edgecolor="white",
            linewidth=0.8,
            alpha=0.9,
            zorder=3,
        )
    _trend(right, score_centered, chrf_centered)
    right.axhline(0, color="#8c959f", linestyle="--", linewidth=1)
    right.axvline(0, color="#8c959f", linestyle="--", linewidth=1)
    right.set_xlim(-35, 35)
    right.set_ylim(-28, 28)
    right.set_xlabel("Self-score minus that language's mean", fontsize=10)
    right.set_ylabel("chrF++ minus that language's mean", fontsize=10)
    right.set_title("Within a language: promising, not confirmed", loc="left", fontsize=12.5, fontweight="semibold", pad=10)
    within_ci = result["within_language_block_bootstrap_ci"]
    right.text(
        0.02,
        0.96,
        f"Centered ρ = {result['within_language_centered_spearman']:.2f}  ·  95% CI [{within_ci[0]:.2f}, {within_ci[1]:.2f}]",
        transform=right.transAxes,
        ha="left",
        va="top",
        fontsize=9.5,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 3},
    )
    right.text(
        0.98,
        0.04,
        "Only five shared verses per language; the interval crosses zero.",
        transform=right.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        color="#57606a",
    )

    handles, labels = left.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.075),
        ncol=4,
        frameon=False,
        fontsize=8.4,
        handletextpad=0.4,
        columnspacing=1.4,
    )
    fig.text(
        0.5,
        0.018,
        "40 calls · 8 sparse-resource languages · 5 shared verses · 20 gold examples · references hidden from Luna · chrF++ measures reference agreement, not human acceptance",
        ha="center",
        fontsize=8.8,
        color="#57606a",
    )
    fig.subplots_adjust(left=0.075, right=0.975, top=0.86, bottom=0.22, wspace=0.25)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, format="svg", facecolor="white")
    plt.close(fig)
    svg = args.output.read_text(encoding="utf-8")
    svg = svg.replace(
        "<svg ",
        '<svg role="img" aria-labelledby="title description" ',
        1,
    )
    root_end = svg.index(">", svg.index("<svg")) + 1
    accessibility = (
        "\n <title id=\"title\">Luna self-assessment versus held-out reference agreement</title>"
        "\n <desc id=\"description\">Across forty translations, Luna's score has "
        "Spearman correlation 0.62 with chrF. After centering within each language, "
        "the correlation is 0.36 with a confidence interval spanning zero.</desc>"
    )
    svg = svg[:root_end] + accessibility + svg[root_end:]
    svg = "\n".join(line.rstrip() for line in svg.splitlines()) + "\n"
    args.output.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
