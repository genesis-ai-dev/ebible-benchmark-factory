#!/usr/bin/env python3
"""Join the original, frontier, GPT-5.6 Luna, and later single-model extensions.

The last extension run is the model under test; earlier ones are stored
comparators. All are verified against the original prompts before analysis.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

from ebiblebench.sampling import stable_seed


COMBINED_PATH = (
    Path(__file__).parent.parent / "low-resource-panel-luna" / "analyze_combined.py"
)
SPEC = importlib.util.spec_from_file_location("luna_combined", COMBINED_PATH)
assert SPEC is not None and SPEC.loader is not None
COMBINED = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMBINED)
ANALYSIS = COMBINED.ANALYSIS

SCREENS = (
    ("minus_luna56", "luna56", "GPT-5.6 Luna"),
    ("minus_fable", "fable", "Claude Fable 5"),
    ("minus_terra", "terra56", "GPT-5.6 Terra"),
)


def render_report(payload: dict) -> str:
    key = payload["target_key"]
    name = payload["target_label"]
    ranked = sorted(
        payload["models"],
        key=lambda model: payload["cells"][f"{model['key']}_k10"]["macro_mean_chrf"],
        reverse=True,
    )
    screens = payload["primary_screens"]
    passed = payload["screens_passed"]
    lines = [
        f"# {len(payload['models'])}-model low-resource panel with {name}",
        "",
        (
            "All immutable runs passed strict cross-run identity checks for "
            "prompts, sources, "
            "references, retrieval indices, selections, and corpus hashes."
        ),
        "",
        "## Ranking at 10 approved examples",
        "",
        "| Model | Mean chrF++ | Failures | Reported cost |",
        "|---|---:|---:|---:|",
    ]
    for model in ranked:
        cell = payload["cells"][f"{model['key']}_k10"]
        lines.append(
            f"| {model['label']} | {cell['macro_mean_chrf']:.2f} | "
            f"{cell['failures']}/{cell['verses']} | "
            f"${cell['reported_cost_usd']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Predeclared decision screens",
            "",
            "| Screen | chrF++ effect (95% CI) | Rule | Result |",
            "|---|---:|---|---|",
        ]
    )
    rules = {
        "upgrade_superiority": ("minus_luna56", "lower bound > 0"),
        "upgrade_noninferiority": ("minus_luna56", "lower bound > −2"),
        "quality_superiority": ("minus_fable", "lower bound > 0"),
        "economic_noninferiority": ("minus_terra", "lower bound > −2"),
    }
    labels = {name: label for name, _, label in SCREENS}
    for rule, (screen, text) in rules.items():
        effect = screens[screen]
        lines.append(
            f"| {name} − {labels[screen]} | {effect['mean_difference']:+.2f} "
            f"`[{effect['ci_low']:+.2f}, {effect['ci_high']:+.2f}]` | {text} | "
            f"{'passed' if passed[rule] else 'not passed'} |"
        )
    zero = payload["anchor_cells"][f"{key}_k00"]
    three = payload["anchor_cells"][f"{key}_k03"]
    ten = payload["anchor_cells"][f"{key}_k10"]
    context = payload["context_effects"]
    lines.extend(
        [
            "",
            f"## Matched {name} context curve",
            "",
            "| k=0 | k=3 | k=10 | 3−0 (95% CI) | 10−3 (95% CI) |",
            "|---:|---:|---:|---:|---:|",
            (
                f"| {zero['macro_mean_chrf']:.2f} | {three['macro_mean_chrf']:.2f} | "
                f"{ten['macro_mean_chrf']:.2f} | "
                f"{context['three_minus_zero']['mean_difference']:+.2f} "
                f"`[{context['three_minus_zero']['ci_low']:+.2f}, "
                f"{context['three_minus_zero']['ci_high']:+.2f}]` | "
                f"{context['ten_minus_three']['mean_difference']:+.2f} "
                f"`[{context['ten_minus_three']['ci_low']:+.2f}, "
                f"{context['ten_minus_three']['ci_high']:+.2f}]` |"
            ),
            "",
            "## Decision",
            "",
            payload["decision"],
            "",
            (
                f"{name} calls were made after the stored comparators. "
                "Exact pairing does not control provider or temporal drift."
            ),
            "",
            (
                f"{name} reasoning effort: {payload['target_reasoning_effort']}. "
                f"Reported API cost: "
                f"${payload['execution']['reported_cost_usd']:.4f}; "
                f"failures: {payload['execution']['failures']} of 40 calls; "
                f"format repairs: {payload['execution']['format_repairs']}."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def decide(passed: dict, name: str) -> str:
    if passed["quality_superiority"]:
        return (
            f"{name} cleared the Fable superiority screen. Advance it to a "
            "contemporaneous new-language confirmation before changing policy."
        )
    if passed["upgrade_superiority"]:
        return (
            f"{name} beat GPT-5.6 Luna with an interval above zero. Weigh it "
            "against 5.6 Luna on price, then confirm on new languages."
        )
    if passed["upgrade_noninferiority"]:
        return (
            f"{name} did not clearly beat GPT-5.6 Luna but stayed within the "
            "−2 chrF margin; choose between them on price."
        )
    return (
        f"{name} did not clear the upgrade screens. Keep GPT-5.6 Luna and the "
        "existing incumbents."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("original_run", type=Path)
    parser.add_argument("frontier_run", type=Path)
    parser.add_argument("luna56_run", type=Path)
    parser.add_argument(
        "extension_runs",
        type=Path,
        nargs="+",
        help="Single-model extension runs; the last one is the model under test",
    )
    parser.add_argument("--bootstrap-samples", type=int)
    args = parser.parse_args()

    runs = {
        name: getattr(args, name).expanduser().resolve()
        for name in ("original_run", "frontier_run", "luna56_run")
    }
    extension_names = [f"extension_{index}" for index in range(len(args.extension_runs))]
    for name, run in zip(extension_names, args.extension_runs):
        runs[name] = run.expanduser().resolve()
    target_name = extension_names[-1]
    manifests = {name: COMBINED.load_manifest(run) for name, run in runs.items()}
    run_rows = {name: ANALYSIS.load_rows(run) for name, run in runs.items()}
    original_manifest = manifests["original_run"]
    original_rows = run_rows["original_run"]

    target_model = manifests[target_name]["plan"]["models"][0]
    key, name = target_model["key"], target_model["label"]
    extensions = [
        ("frontier_run", COMBINED.FRONTIER_KEYS, 120, "frontier extension"),
        ("luna56_run", {COMBINED.LUNA_KEY}, 40, "GPT-5.6 Luna extension"),
    ]
    extension_keys = set()
    for extension in extension_names:
        plan_models = manifests[extension]["plan"]["models"]
        if len(plan_models) != 1:
            raise ValueError(f"{extension} must add exactly one model")
        extension_keys.add(plan_models[0]["key"])
        extensions.append(
            (extension, {plan_models[0]["key"]}, 40, f"{plan_models[0]['label']} extension")
        )
    identities = {
        name: COMBINED.verify_extension(
            original_manifest,
            manifests[name],
            original_rows,
            run_rows[name],
            expected_arms=arms,
            expected_rows=count,
            label=label,
        )
        for name, arms, count, label in extensions
    }

    models = [model for manifest in manifests.values() for model in manifest["plan"]["models"]]
    if len(extension_keys) != len(extension_names) or extension_keys & COMBINED.ALL_KEYS:
        raise ValueError("Extension model keys must be new and distinct")
    model_keys = [model["key"] for model in models]
    if len(model_keys) != len(set(model_keys)) or set(model_keys) != (
        COMBINED.ALL_KEYS | extension_keys
    ):
        raise ValueError("Combined panel contains duplicate or missing model keys")
    rows = [row for name in runs for row in run_rows[name]]
    new_rows = run_rows[target_name]
    plan = manifests[target_name]["plan"]
    samples = args.bootstrap_samples or int(plan["inference"]["bootstrap_samples"])
    seed = int(plan["sampling"]["seed"])
    margin = float(plan["inference"]["practical_difference_chrf"])

    cells = {
        f"{model['key']}_k{count:02d}": ANALYSIS.macro_cell(rows, model["key"], count)
        for model in models
        for count in (0, 3, 10)
    }
    anchor_cells = {
        f"{model['key']}_k{count:02d}": ANALYSIS.macro_cell(
            rows, model["key"], count, anchor_only=True
        )
        for model in models
        for count in (0, 3, 10)
    }
    ten_rows = ANALYSIS.rows_at_count(rows, 10)
    primary = {
        name: ANALYSIS.hierarchical_effect(
            ten_rows,
            key,
            comparator,
            samples=samples,
            seed=stable_seed(seed, key, name),
            practical_margin=margin,
        )
        for name, comparator, _ in SCREENS
    }
    passed = {
        "upgrade_superiority": primary["minus_luna56"]["ci_low"] > 0,
        "upgrade_noninferiority": primary["minus_luna56"]["ci_low"] > -margin,
        "quality_superiority": primary["minus_fable"]["ci_low"] > 0,
        "economic_noninferiority": primary["minus_terra"]["ci_low"] > -margin,
    }

    matched = ANALYSIS.context_rows(rows, key)
    context_effects = {
        name: ANALYSIS.hierarchical_effect(
            matched,
            high,
            low,
            samples=samples,
            seed=stable_seed(seed, key, name.replace("_", "-")),
            practical_margin=margin,
        )
        for name, high, low in (
            ("three_minus_zero", "k03", "k00"),
            ("ten_minus_three", "k10", "k03"),
            ("ten_minus_zero", "k10", "k00"),
        )
    }
    versus_existing = {
        model["key"]: ANALYSIS.hierarchical_effect(
            ten_rows,
            key,
            model["key"],
            samples=samples,
            seed=stable_seed(seed, key, "minus", model["key"]),
            practical_margin=margin,
        )
        for model in models
        if model["key"] != key
    }

    payload = {
        "analysis_status": "predeclared incremental panel screen",
        "target_key": key,
        "target_label": name,
        "target_reasoning_effort": target_model["reasoning_effort"],
        "run_ids": {name: manifest["run_id"] for name, manifest in manifests.items()},
        "cross_run_identity": identities,
        "models": models,
        "cells": cells,
        "anchor_cells": anchor_cells,
        "primary_screens": primary,
        "screens_passed": passed,
        "context_effects": context_effects,
        "versus_existing_at_10": versus_existing,
        "decision": decide(passed, name),
        "execution": {
            "reported_cost_usd": sum(
                float(row["completion"].get("cost") or 0) for row in new_rows
            ),
            "failures": sum(bool(row["completion"].get("error")) for row in new_rows),
            "format_repairs": sum(bool(row.get("format_repair_used")) for row in new_rows),
            "actual_model_counts": dict(
                Counter(row["completion"].get("actual_model") or "<missing>" for row in new_rows)
            ),
            "provider_counts": dict(
                Counter(row["completion"].get("provider") or "<missing>" for row in new_rows)
            ),
        },
    }
    out = runs[target_name]
    prefix = f"{len(models)}-model"
    (out / f"{prefix}-analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = render_report(payload)
    (out / f"{prefix}-report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
