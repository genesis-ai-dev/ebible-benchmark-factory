#!/usr/bin/env python3
"""Language-clustered analysis for Luna at 10, 15, and 20 examples."""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

from ebiblebench.sampling import stable_seed
from ebiblebench.statistics import holm_adjust


ANALYZE_PATH = (
    Path(__file__).parent.parent / "low-resource-panel-frontier" / "analyze.py"
)
SPEC = importlib.util.spec_from_file_location("panel_analysis", ANALYZE_PATH)
assert SPEC is not None and SPEC.loader is not None
ANALYSIS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYSIS)


def render_report(payload: dict) -> str:
    lines = [
        "# GPT-5.6 Luna cardinality result",
        "",
        (
            "All three counts use the same 24 verses, with languages weighted "
            "equally and each lower-count retrieval nested inside the next."
        ),
        "",
        "## Quality and execution",
        "",
        "| Gold examples | Mean chrF++ | Failures | Mean prompt tokens | Reported cost |",
        "|---:|---:|---:|---:|---:|",
    ]
    for count in (10, 15, 20):
        cell = payload["cells"][f"k{count:02d}"]
        lines.append(
            f"| {count} | {cell['macro_mean_chrf']:.2f} | "
            f"{cell['failures']}/{cell['verses']} | "
            f"{cell['mean_prompt_tokens']:.0f} | "
            f"${cell['reported_cost_usd']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Predeclared adjacent-count effects",
            "",
            "| Contrast | chrF++ effect (95% CI) | Holm p | Resolved increase? |",
            "|---|---:|---:|---|",
        ]
    )
    for key, label in (
        ("fifteen_minus_ten", "15 − 10"),
        ("twenty_minus_fifteen", "20 − 15"),
    ):
        effect = payload["primary_effects"][key]
        lines.append(
            f"| {label} | {effect['mean_difference']:+.2f} "
            f"`[{effect['ci_low']:+.2f}, {effect['ci_high']:+.2f}]` | "
            f"{effect['holm_adjusted_p']:.4f} | "
            f"{'yes' if effect['resolved_increase'] else 'no'} |"
        )
    total = payload["secondary_effects"]["twenty_minus_ten"]
    lines.extend(
        [
            "",
            "## Secondary total effect",
            "",
            (
                f"Twenty minus ten examples was {total['mean_difference']:+.2f} "
                f"chrF++ `[{total['ci_low']:+.2f}, {total['ci_high']:+.2f}]`."
            ),
            "",
            "## Decision",
            "",
            payload["decision"],
            "",
            (
                f"Reported API cost: ${payload['execution']['reported_cost_usd']:.4f}; "
                f"failures: {payload['execution']['failures']} of 72 calls; "
                f"format repairs: {payload['execution']['format_repairs']}."
            ),
            "",
        ]
    )
    if payload["no_format_repair_sensitivity"].get("status") == "available":
        sensitivity = payload["no_format_repair_sensitivity"]
        lines.extend(
            [
                "## Post-hoc no-format-repair sensitivity",
                "",
                (
                    f"Across {sensitivity['complete_units']} complete paired units, "
                    f"15−10 was {sensitivity['fifteen_minus_ten']['mean_difference']:+.2f} "
                    f"`[{sensitivity['fifteen_minus_ten']['ci_low']:+.2f}, "
                    f"{sensitivity['fifteen_minus_ten']['ci_high']:+.2f}]` and "
                    f"20−15 was {sensitivity['twenty_minus_fifteen']['mean_difference']:+.2f} "
                    f"`[{sensitivity['twenty_minus_fifteen']['ci_low']:+.2f}, "
                    f"{sensitivity['twenty_minus_fifteen']['ci_high']:+.2f}]`."
                ),
                "",
                "This diagnostic does not replace intent-to-treat.",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--bootstrap-samples", type=int)
    args = parser.parse_args()
    run = args.run.expanduser().resolve()
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    rows = ANALYSIS.load_rows(run)
    if manifest.get("status") != "complete" or len(rows) != 72:
        raise ValueError("The immutable full run must contain 72 completed rows")
    if {row["arm"] for row in rows} != {"k10", "k15", "k20"}:
        raise ValueError("The run does not contain the three frozen count arms")
    plan = manifest["plan"]
    samples = args.bootstrap_samples or int(plan["inference"]["bootstrap_samples"])
    seed = int(plan["sampling"]["seed"])
    margin = float(plan["inference"]["practical_difference_chrf"])

    cells = {
        f"k{count:02d}": ANALYSIS.macro_cell(rows, f"k{count:02d}", count)
        for count in (10, 15, 20)
    }
    primary = {
        "fifteen_minus_ten": ANALYSIS.hierarchical_effect(
            rows,
            "k15",
            "k10",
            samples=samples,
            seed=stable_seed(seed, "luna", "fifteen-minus-ten"),
            practical_margin=margin,
        ),
        "twenty_minus_fifteen": ANALYSIS.hierarchical_effect(
            rows,
            "k20",
            "k15",
            samples=samples,
            seed=stable_seed(seed, "luna", "twenty-minus-fifteen"),
            practical_margin=margin,
        ),
    }
    adjusted = holm_adjust(
        {key: effect["bootstrap_two_sided_p"] for key, effect in primary.items()}
    )
    for key, effect in primary.items():
        effect["holm_adjusted_p"] = adjusted[key]
        effect["resolved_increase"] = (
            effect["ci_low"] > 0 and effect["holm_adjusted_p"] < 0.05
        )
    secondary = {
        "twenty_minus_ten": ANALYSIS.hierarchical_effect(
            rows,
            "k20",
            "k10",
            samples=samples,
            seed=stable_seed(seed, "luna", "twenty-minus-ten"),
            practical_margin=margin,
        )
    }

    first = primary["fifteen_minus_ten"]["resolved_increase"]
    second = primary["twenty_minus_fifteen"]["resolved_increase"]
    total_resolved = secondary["twenty_minus_ten"]["ci_low"] > 0
    if first and second:
        decision = (
            "Both adjacent increases resolved. Use 20 Luna examples among the "
            "tested counts, while treating 20 as the tested ceiling rather than a "
            "universal optimum."
        )
    elif first:
        decision = (
            "Fifteen examples resolved above ten, while twenty did not resolve "
            "above fifteen. Use 15 Luna examples as the smallest supported setting."
        )
    elif second and total_resolved:
        decision = (
            "The 15-example step was unresolved, but 20 resolved above both 15 and "
            "10. Use 20 Luna examples among the tested settings."
        )
    else:
        decision = (
            "Neither adjacent increase resolved under the frozen rule. Retain 10 "
            "Luna examples; additional context may help, but this run did not "
            "support paying for it as a default."
        )

    repaired_units = {
        row["unit_id"] for row in rows if row.get("format_repair_used")
    }
    if repaired_units:
        clean_rows = [row for row in rows if row["unit_id"] not in repaired_units]
        sensitivity = {
            "status": "available",
            "complete_units": len({row["unit_id"] for row in clean_rows}),
            "fifteen_minus_ten": ANALYSIS.hierarchical_effect(
                clean_rows,
                "k15",
                "k10",
                samples=samples,
                seed=stable_seed(seed, "luna", "clean-fifteen-minus-ten"),
                practical_margin=margin,
            ),
            "twenty_minus_fifteen": ANALYSIS.hierarchical_effect(
                clean_rows,
                "k20",
                "k15",
                samples=samples,
                seed=stable_seed(seed, "luna", "clean-twenty-minus-fifteen"),
                practical_margin=margin,
            ),
        }
    else:
        sensitivity = {"status": "not_needed", "complete_units": 24}

    payload = {
        "analysis_status": "predeclared paired Luna cardinality experiment",
        "run_id": manifest["run_id"],
        "counts": [10, 15, 20],
        "languages": list(plan["language_panel"]),
        "cells": cells,
        "primary_effects": primary,
        "secondary_effects": secondary,
        "no_format_repair_sensitivity": sensitivity,
        "decision": decision,
        "execution": {
            "trials": len(rows),
            "failures": sum(bool(row["completion"].get("error")) for row in rows),
            "format_repairs": sum(bool(row.get("format_repair_used")) for row in rows),
            "reported_cost_usd": sum(
                float(row["completion"].get("cost") or 0) for row in rows
            ),
            "actual_model_counts": dict(
                Counter(
                    row["completion"].get("actual_model") or "<missing>"
                    for row in rows
                )
            ),
            "provider_counts": dict(
                Counter(
                    row["completion"].get("provider") or "<missing>"
                    for row in rows
                )
            ),
        },
    }
    (run / "cardinality-analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (run / "cardinality-report.md").write_text(
        render_report(payload), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
