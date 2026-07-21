#!/usr/bin/env python3
"""Join the immutable original, frontier, and Luna runs after strict checks."""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

from ebiblebench.sampling import stable_seed


ANALYZE_PATH = (
    Path(__file__).parent.parent / "low-resource-panel-frontier" / "analyze.py"
)
SPEC = importlib.util.spec_from_file_location("panel_analysis", ANALYZE_PATH)
assert SPEC is not None and SPEC.loader is not None
ANALYSIS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYSIS)

OLD_KEYS = {"fable", "sonnet", "qwen"}
FRONTIER_KEYS = {"opus48", "kimi_k3", "terra56"}
LUNA_KEY = "luna56"
ALL_KEYS = OLD_KEYS | FRONTIER_KEYS | {LUNA_KEY}


def load_manifest(run: Path) -> dict:
    return json.loads((run / "manifest.json").read_text(encoding="utf-8"))


def selection_hashes(manifest: dict) -> dict[str, str]:
    return {
        name: value["sha256"]
        for name, value in manifest["selection_files"].items()
    }


def panel_hashes(manifest: dict) -> list[str]:
    return [row["sha256"] for row in manifest["corpus"]["target_panel_files"]]


def verify_extension(
    parent_manifest: dict,
    extension_manifest: dict,
    parent_rows: list[dict],
    extension_rows: list[dict],
    *,
    expected_arms: set[str],
    expected_rows: int,
    label: str,
) -> dict:
    if len(parent_rows) != 120 or {row["arm"] for row in parent_rows} != OLD_KEYS:
        raise ValueError("The original immutable run is not the frozen 120-row panel")
    if len(extension_rows) != expected_rows:
        raise ValueError(f"{label} must contain exactly {expected_rows} rows")
    if {row["arm"] for row in extension_rows} != expected_arms:
        raise ValueError(f"{label} contains unexpected model arms")
    if parent_manifest.get("status") != "complete":
        raise ValueError("Original manifest is not complete")
    if extension_manifest.get("status") != "complete":
        raise ValueError(f"{label} manifest is not complete")

    if parent_manifest["approved_pool_indices"] != extension_manifest[
        "approved_pool_indices"
    ]:
        raise ValueError(f"Approved pools differ for {label}")
    if parent_manifest["evaluation_units"] != extension_manifest["evaluation_units"]:
        raise ValueError(f"Evaluation assignments differ for {label}")
    if selection_hashes(parent_manifest) != selection_hashes(extension_manifest):
        raise ValueError(f"Selection-file hashes differ for {label}")

    parent_corpus = parent_manifest["corpus"]
    extension_corpus = extension_manifest["corpus"]
    for field in ("source_sha256", "target_sha256", "verse_references_sha256"):
        if parent_corpus[field] != extension_corpus[field]:
            raise ValueError(f"Corpus field {field} differs for {label}")
    if panel_hashes(parent_manifest) != panel_hashes(extension_manifest):
        raise ValueError(f"Target-panel hashes differ for {label}")

    parent_by_unit = {
        row["unit_id"]: row for row in parent_rows if row["arm"] == "fable"
    }
    extension_units = {row["unit_id"] for row in extension_rows}
    if set(parent_by_unit) != extension_units or len(extension_units) != 40:
        raise ValueError(f"The 40 frozen condition units differ for {label}")

    fields = (
        "messages",
        "prompt_hash",
        "source_text",
        "reference_text",
        "line_number",
        "output_tag",
        "require_output_tag",
        "max_tokens",
    )
    metadata_fields = (
        "target_index",
        "verse_reference",
        "example_indices",
        "history_indices",
        "history_mode",
        "retrieval_strategy",
        "retrieved_example_count",
        "retrieval_prefix_sha256",
        "source_block_id",
        "anchor_for_context_curve",
        "verse_slot_within_language",
        "language_code",
        "target_sha256",
    )
    for row in extension_rows:
        parent = parent_by_unit[row["unit_id"]]
        for field in fields:
            if row[field] != parent[field]:
                raise ValueError(f"Field {field} differs for {label} {row['unit_id']}")
        for field in metadata_fields:
            if row["metadata"].get(field) != parent["metadata"].get(field):
                raise ValueError(
                    f"Metadata {field} differs for {label} {row['unit_id']}"
                )
        if row["metadata"].get("extension_parent_prompt_hash") != parent[
            "prompt_hash"
        ]:
            raise ValueError(f"Parent prompt link broke for {label} {row['unit_id']}")

    return {
        "status": "passed",
        "label": label,
        "condition_units": len(extension_units),
        "prompt_hashes_verified": len(extension_rows),
        "approved_indices": len(parent_manifest["approved_pool_indices"]),
        "evaluation_units": len(parent_manifest["evaluation_units"]),
        "selection_hashes": selection_hashes(parent_manifest),
        "source_sha256": parent_corpus["source_sha256"],
        "target_panel_sha256": panel_hashes(parent_manifest),
    }


def render_report(payload: dict) -> str:
    labels = {model["key"]: model["label"] for model in payload["models"]}
    ranked = sorted(
        payload["models"],
        key=lambda model: payload["cells"][f"{model['key']}_k10"][
            "macro_mean_chrf"
        ],
        reverse=True,
    )
    quality = payload["primary_screens"]["luna_minus_fable"]
    economic = payload["primary_screens"]["luna_minus_terra"]
    context = payload["luna_context_effects"]
    lines = [
        "# Seven-model low-resource panel with GPT-5.6 Luna",
        "",
        (
            "The original, frontier, and Luna immutable runs passed strict "
            "cross-run identity checks for prompts, sources, references, retrieval "
            "indices, selections, and corpus hashes."
        ),
        "",
        "## Seven-model ranking at 10 approved examples",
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
            (
                f"| Luna − Fable | {quality['mean_difference']:+.2f} "
                f"`[{quality['ci_low']:+.2f}, {quality['ci_high']:+.2f}]` | "
                "lower bound > 0 | "
                f"{'passed' if payload['quality_superiority_passed'] else 'not passed'} |"
            ),
            (
                f"| Luna − Terra | {economic['mean_difference']:+.2f} "
                f"`[{economic['ci_low']:+.2f}, {economic['ci_high']:+.2f}]` | "
                "lower bound > −2 | "
                f"{'passed' if payload['terra_noninferiority_screen_passed'] else 'not passed'} |"
            ),
            "",
            "## Post-hoc no-format-repair sensitivity",
            "",
            "| Contrast | Paired verses | chrF++ effect (95% CI) |",
            "|---|---:|---:|",
            (
                f"| Luna − Fable | "
                f"{payload['no_format_repair_sensitivity']['luna_minus_fable']['paired_verses']} | "
                f"{payload['no_format_repair_sensitivity']['luna_minus_fable']['mean_difference']:+.2f} "
                f"`[{payload['no_format_repair_sensitivity']['luna_minus_fable']['ci_low']:+.2f}, "
                f"{payload['no_format_repair_sensitivity']['luna_minus_fable']['ci_high']:+.2f}]` |"
            ),
            (
                f"| Luna − Terra | "
                f"{payload['no_format_repair_sensitivity']['luna_minus_terra']['paired_verses']} | "
                f"{payload['no_format_repair_sensitivity']['luna_minus_terra']['mean_difference']:+.2f} "
                f"`[{payload['no_format_repair_sensitivity']['luna_minus_terra']['ci_low']:+.2f}, "
                f"{payload['no_format_repair_sensitivity']['luna_minus_terra']['ci_high']:+.2f}]` |"
            ),
            "",
            (
                "This diagnostic excludes four Luna outputs whose missing wrapper "
                "tag was repaired locally; it does not replace intent-to-treat."
            ),
            "",
            "## Matched Luna context curve",
            "",
            "| k=0 | k=3 | k=10 | 3−0 (95% CI) | 10−3 (95% CI) |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    zero = payload["anchor_cells"]["luna56_k00"]
    three = payload["anchor_cells"]["luna56_k03"]
    ten = payload["anchor_cells"]["luna56_k10"]
    three_effect = context["three_minus_zero"]
    ten_effect = context["ten_minus_three"]
    lines.append(
        f"| {zero['macro_mean_chrf']:.2f} | {three['macro_mean_chrf']:.2f} | "
        f"{ten['macro_mean_chrf']:.2f} | {three_effect['mean_difference']:+.2f} "
        f"`[{three_effect['ci_low']:+.2f}, {three_effect['ci_high']:+.2f}]` | "
        f"{ten_effect['mean_difference']:+.2f} "
        f"`[{ten_effect['ci_low']:+.2f}, {ten_effect['ci_high']:+.2f}]` |"
    )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            payload["decision"],
            "",
            (
                "Luna calls were made after the stored comparators. Exact pairing "
                "does not control provider or temporal drift; confirm a replacement "
                "with models run together on newly selected languages."
            ),
            "",
            (
                f"Luna reported API cost: "
                f"${payload['execution']['luna_reported_cost_usd']:.4f}; "
                f"failures: {payload['execution']['luna_failures']} of 40 calls."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("original_run", type=Path)
    parser.add_argument("frontier_run", type=Path)
    parser.add_argument("luna_run", type=Path)
    parser.add_argument("--bootstrap-samples", type=int)
    args = parser.parse_args()

    original_run = args.original_run.expanduser().resolve()
    frontier_run = args.frontier_run.expanduser().resolve()
    luna_run = args.luna_run.expanduser().resolve()
    original_manifest = load_manifest(original_run)
    frontier_manifest = load_manifest(frontier_run)
    luna_manifest = load_manifest(luna_run)
    original_rows = ANALYSIS.load_rows(original_run)
    frontier_rows = ANALYSIS.load_rows(frontier_run)
    luna_rows = ANALYSIS.load_rows(luna_run)

    identities = {
        "frontier": verify_extension(
            original_manifest,
            frontier_manifest,
            original_rows,
            frontier_rows,
            expected_arms=FRONTIER_KEYS,
            expected_rows=120,
            label="frontier extension",
        ),
        "luna": verify_extension(
            original_manifest,
            luna_manifest,
            original_rows,
            luna_rows,
            expected_arms={LUNA_KEY},
            expected_rows=40,
            label="Luna extension",
        ),
    }

    models = (
        list(original_manifest["plan"]["models"])
        + list(frontier_manifest["plan"]["models"])
        + list(luna_manifest["plan"]["models"])
    )
    if {model["key"] for model in models} != ALL_KEYS:
        raise ValueError("Combined panel does not contain the seven frozen model keys")
    rows = original_rows + frontier_rows + luna_rows
    plan = luna_manifest["plan"]
    samples = args.bootstrap_samples or int(plan["inference"]["bootstrap_samples"])
    seed = int(plan["sampling"]["seed"])
    margin = float(plan["inference"]["practical_difference_chrf"])

    cells = {
        f"{model['key']}_k{count:02d}": ANALYSIS.macro_cell(
            rows, model["key"], count
        )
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
        "luna_minus_fable": ANALYSIS.hierarchical_effect(
            ten_rows,
            LUNA_KEY,
            "fable",
            samples=samples,
            seed=stable_seed(seed, LUNA_KEY, "minus-fable"),
            practical_margin=margin,
        ),
        "luna_minus_terra": ANALYSIS.hierarchical_effect(
            ten_rows,
            LUNA_KEY,
            "terra56",
            samples=samples,
            seed=stable_seed(seed, LUNA_KEY, "minus-terra"),
            practical_margin=margin,
        ),
    }
    quality_passed = primary["luna_minus_fable"]["ci_low"] > 0
    noninferiority_passed = primary["luna_minus_terra"]["ci_low"] > -margin

    matched = ANALYSIS.context_rows(rows, LUNA_KEY)
    context_effects = {
        "three_minus_zero": ANALYSIS.hierarchical_effect(
            matched,
            "k03",
            "k00",
            samples=samples,
            seed=stable_seed(seed, LUNA_KEY, "three-minus-zero"),
            practical_margin=margin,
        ),
        "ten_minus_three": ANALYSIS.hierarchical_effect(
            matched,
            "k10",
            "k03",
            samples=samples,
            seed=stable_seed(seed, LUNA_KEY, "ten-minus-three"),
            practical_margin=margin,
        ),
        "ten_minus_zero": ANALYSIS.hierarchical_effect(
            matched,
            "k10",
            "k00",
            samples=samples,
            seed=stable_seed(seed, LUNA_KEY, "ten-minus-zero"),
            practical_margin=margin,
        ),
    }
    versus_existing = {}
    for model in models:
        key = model["key"]
        if key == LUNA_KEY:
            continue
        versus_existing[key] = ANALYSIS.hierarchical_effect(
            ten_rows,
            LUNA_KEY,
            key,
            samples=samples,
            seed=stable_seed(seed, LUNA_KEY, "minus", key),
            practical_margin=margin,
        )

    repaired_luna_units = {
        row["unit_id"]
        for row in ten_rows
        if row["arm"] == LUNA_KEY and row.get("format_repair_used")
    }
    no_repair_rows = [
        row for row in ten_rows if row["unit_id"] not in repaired_luna_units
    ]
    no_repair_sensitivity = {
        "luna_minus_fable": ANALYSIS.hierarchical_effect(
            no_repair_rows,
            LUNA_KEY,
            "fable",
            samples=samples,
            seed=stable_seed(seed, LUNA_KEY, "no-repair-minus-fable"),
            practical_margin=margin,
        ),
        "luna_minus_terra": ANALYSIS.hierarchical_effect(
            no_repair_rows,
            LUNA_KEY,
            "terra56",
            samples=samples,
            seed=stable_seed(seed, LUNA_KEY, "no-repair-minus-terra"),
            practical_margin=margin,
        ),
    }

    if quality_passed:
        decision = (
            "Luna cleared the frozen Fable superiority screen. Advance it to a "
            "new-language contemporaneous confirmation before changing policy."
        )
    elif noninferiority_passed:
        decision = (
            "Luna did not clear Fable, but passed the frozen −2 chrF Terra "
            "noninferiority screen. Advance Luna as the economical candidate for "
            "a contemporaneous new-language confirmation."
        )
    else:
        decision = (
            "Luna did not clear either predeclared screen. Retain Fable as quality "
            "incumbent and Terra as the economical confirmation candidate."
        )

    payload = {
        "analysis_status": "predeclared incremental seven-model panel screen",
        "run_ids": {
            "original": original_manifest["run_id"],
            "frontier": frontier_manifest["run_id"],
            "luna": luna_manifest["run_id"],
        },
        "cross_run_identity": identities,
        "models": models,
        "cells": cells,
        "anchor_cells": anchor_cells,
        "primary_screens": primary,
        "quality_superiority_passed": quality_passed,
        "terra_noninferiority_screen_passed": noninferiority_passed,
        "luna_context_effects": context_effects,
        "luna_versus_existing_at_10": versus_existing,
        "no_format_repair_sensitivity": no_repair_sensitivity,
        "decision": decision,
        "execution": {
            "luna_reported_cost_usd": sum(
                float(row["completion"].get("cost") or 0) for row in luna_rows
            ),
            "combined_reported_cost_usd": sum(
                float(row["completion"].get("cost") or 0) for row in rows
            ),
            "luna_failures": sum(
                bool(row["completion"].get("error")) for row in luna_rows
            ),
            "combined_failures": sum(
                bool(row["completion"].get("error")) for row in rows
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
    (luna_run / "seven-model-analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (luna_run / "seven-model-report.md").write_text(
        render_report(payload), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
