#!/usr/bin/env python3
"""Plot the mandatory-revision Terra result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from design import FORCED_AGENT_ARM, FORCED_REVIEW_ARM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("analysis", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.analysis.read_text(encoding="utf-8"))
    comparisons = result["comparisons"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    figure, (effects, outcomes) = plt.subplots(
        1, 2, figsize=(12.2, 6.2), gridspec_kw={"width_ratios": [1.15, 0.85]}
    )
    figure.patch.set_facecolor("white")

    effect_keys = [
        "no_tools_minus_baseline",
        "agent_minus_baseline",
        "agent_minus_no_tools",
    ]
    effect_labels = [
        "Forced raw review\nminus original",
        "Forced corpus agent\nminus original",
        "Corpus agent\nminus raw review",
    ]
    colors = ["#0284C7", "#F97316", "#7C3AED"]
    y = np.arange(3)
    for position, key, color in zip(y, effect_keys, colors):
        effect = comparisons[key]
        mean = effect["mean_difference"]
        low = effect["ci_low"]
        high = effect["ci_high"]
        effects.errorbar(
            mean,
            position,
            xerr=[[mean - low], [high - mean]],
            fmt="o",
            markersize=9,
            color=color,
            ecolor=color,
            elinewidth=3,
            capsize=5,
        )
        effects.text(
            high + 0.18,
            position,
            f"{mean:+.2f}  [{low:+.2f}, {high:+.2f}]",
            va="center",
            color="#334155",
            fontsize=10,
        )
    effects.axvline(0, color="#334155", linewidth=1.3)
    effects.axvspan(-2, 2, color="#E2E8F0", alpha=0.45, zorder=-2)
    effects.set_yticks(y, effect_labels)
    effects.invert_yaxis()
    effects.set_xlim(-4.2, 4.3)
    effects.set_xlabel("Equal-language paired chrF++ difference (95% bootstrap CI)")
    effects.set_title("No detectable quality gain", fontweight="bold", pad=12)
    effects.grid(axis="x", color="#E2E8F0")
    effects.set_axisbelow(True)

    arms = [FORCED_REVIEW_ARM, FORCED_AGENT_ARM]
    system_labels = ["Raw review", "Corpus agent"]
    improved = [result["change_behavior"][arm]["changed_outputs_improved"] for arm in arms]
    harmed = [result["change_behavior"][arm]["changed_outputs_harmed"] for arm in arms]
    unchanged = [36 - better - worse for better, worse in zip(improved, harmed)]
    positions = np.arange(2)
    outcomes.barh(positions, improved, color="#0F766E", label="Improved")
    outcomes.barh(
        positions, harmed, left=improved, color="#C2410C", label="Harmed"
    )
    outcomes.barh(
        positions,
        unchanged,
        left=np.array(improved) + np.array(harmed),
        color="#94A3B8",
        label="Unchanged / noncompliant",
    )
    for position, better, worse, same in zip(positions, improved, harmed, unchanged):
        outcomes.text(
            better / 2,
            position,
            f"{better}\nbetter",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
        )
        outcomes.text(
            better + worse / 2,
            position,
            f"{worse}\nworse",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
        )
        if same:
            outcomes.text(
                better + worse + same / 2,
                position,
                str(same),
                ha="center",
                va="center",
                color="#0F172A",
                fontweight="bold",
            )
    outcomes.set_yticks(positions, system_labels)
    outcomes.invert_yaxis()
    outcomes.set_xlim(0, 38)
    outcomes.set_xticks([0, 12, 24, 36])
    outcomes.set_xlabel("Translations")
    outcomes.set_title("Most forced edits hurt chrF++", fontweight="bold", pad=12)
    outcomes.grid(axis="x", color="#E2E8F0")
    outcomes.set_axisbelow(True)
    outcomes.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.36),
        ncol=1,
        frameon=False,
        fontsize=9,
    )

    figure.suptitle(
        "Forcing Terra to revise did not improve measured quality",
        x=0.07,
        y=0.975,
        ha="left",
        fontsize=17,
        fontweight="bold",
        color="#0F172A",
    )
    figure.text(
        0.07,
        0.92,
        "12 languages × 3 verses · frozen top-10 drafts · reasoning disabled",
        ha="left",
        color="#475569",
        fontsize=10.5,
    )
    figure.text(
        0.5,
        0.018,
        "Exploratory same-panel test. One raw cell resisted five mandatory-edit prompts and is scored as its actual unchanged output.",
        ha="center",
        color="#64748B",
        fontsize=8.8,
    )
    figure.subplots_adjust(
        left=0.16, right=0.97, top=0.81, bottom=0.24, wspace=0.48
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
            '\n <title id="title">Mandatory Terra revision result</title>'
            '\n <desc id="description">Forced raw review changed 35 of 36 '
            "translations and forced corpus-agent review changed all 36. Both "
            "averaged about 0.49 chrF below the original drafts, with uncertainty "
            "intervals spanning zero; the agent and raw review were effectively tied.</desc>"
        )
        svg = svg[:root_end] + accessibility + svg[root_end:]
        svg = "\n".join(line.rstrip() for line in svg.splitlines()) + "\n"
        args.output.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
