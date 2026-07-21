#!/usr/bin/env python3
"""Join immutable incumbent and extension runs after strict identity checks."""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
from collections import Counter
from pathlib import Path

from ebiblebench.sampling import stable_seed
from ebiblebench.statistics import holm_adjust


ANALYZE_PATH = Path(__file__).with_name("analyze.py")
SPEC = importlib.util.spec_from_file_location("frontier_panel_analysis", ANALYZE_PATH)
assert SPEC is not None and SPEC.loader is not None
ANALYSIS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYSIS)

INCUMBENT = "fable"
OLD_KEYS = {"fable", "sonnet", "qwen"}
NEW_KEYS = {"opus48", "kimi_k3", "terra56"}


def load_manifest(run: Path) -> dict:
    return json.loads((run / "manifest.json").read_text(encoding="utf-8"))


def selection_hashes(manifest: dict) -> dict[str, str]:
    return {
        name: value["sha256"]
        for name, value in manifest["selection_files"].items()
    }


def panel_hashes(manifest: dict) -> list[str]:
    return [row["sha256"] for row in manifest["corpus"]["target_panel_files"]]


def verify_cross_run_identity(
    incumbent_manifest: dict,
    extension_manifest: dict,
    incumbent_rows: list[dict],
    extension_rows: list[dict],
) -> dict:
    if len(incumbent_rows) != 120 or len(extension_rows) != 120:
        raise ValueError("Both immutable full runs must contain exactly 120 rows")
    if {row["arm"] for row in incumbent_rows} != OLD_KEYS:
        raise ValueError("Incumbent run does not contain the expected original arms")
    if {row["arm"] for row in extension_rows} != NEW_KEYS:
        raise ValueError("Extension run does not contain the exact requested arms")
    if incumbent_manifest.get("status") != "complete":
        raise ValueError("Incumbent manifest is not complete")
    if extension_manifest.get("status") != "complete":
        raise ValueError("Extension manifest is not complete")
    if incumbent_manifest["approved_pool_indices"] != extension_manifest[
        "approved_pool_indices"
    ]:
        raise ValueError("Approved pools differ across runs")
    if incumbent_manifest["evaluation_units"] != extension_manifest[
        "evaluation_units"
    ]:
        raise ValueError("Evaluation assignments differ across runs")
    if selection_hashes(incumbent_manifest) != selection_hashes(extension_manifest):
        raise ValueError("Frozen selection-file hashes differ across runs")
    incumbent_corpus = incumbent_manifest["corpus"]
    extension_corpus = extension_manifest["corpus"]
    for field in ("source_sha256", "target_sha256", "verse_references_sha256"):
        if incumbent_corpus[field] != extension_corpus[field]:
            raise ValueError(f"Corpus field {field} differs across runs")
    if panel_hashes(incumbent_manifest) != panel_hashes(extension_manifest):
        raise ValueError("Target-panel corpus hashes differ across runs")

    incumbent_by_unit = {
        row["unit_id"]: row for row in incumbent_rows if row["arm"] == INCUMBENT
    }
    extension_units = {row["unit_id"] for row in extension_rows}
    if set(incumbent_by_unit) != extension_units or len(extension_units) != 40:
        raise ValueError("The 40 condition units differ across runs")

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
        incumbent = incumbent_by_unit[row["unit_id"]]
        for field in fields:
            if row[field] != incumbent[field]:
                raise ValueError(f"Cross-run field {field} differs for {row['unit_id']}")
        for field in metadata_fields:
            if row["metadata"].get(field) != incumbent["metadata"].get(field):
                raise ValueError(
                    f"Cross-run metadata {field} differs for {row['unit_id']}"
                )
        if row["metadata"].get("extension_parent_prompt_hash") != incumbent[
            "prompt_hash"
        ]:
            raise ValueError(f"Parent prompt link is broken for {row['unit_id']}")

    return {
        "status": "passed",
        "condition_units": len(extension_units),
        "prompt_hashes_verified": len(extension_rows),
        "approved_indices": len(incumbent_manifest["approved_pool_indices"]),
        "evaluation_units": len(incumbent_manifest["evaluation_units"]),
        "selection_hashes": selection_hashes(incumbent_manifest),
        "source_sha256": incumbent_corpus["source_sha256"],
        "target_panel_sha256": panel_hashes(incumbent_manifest),
        "temperature_note": (
            "Prompts and caps are byte-identical. The extension omits the optional "
            "temperature parameter because Kimi K3 and GPT-5.6 Terra do not "
            "advertise support; the original run requested temperature 0.0."
        ),
    }


def render_report(payload: dict) -> str:
    labels = {model["key"]: model["label"] for model in payload["models"]}
    lines = [
        "# Six-model low-resource panel extension",
        "",
        (
            "The old and new immutable runs passed strict equality checks for all "
            "40 condition units, prompts, sources, references, retrieval indices, "
            "selection hashes, and corpus hashes."
        ),
        "",
        "## Six-model ranking at 10 approved examples",
        "",
        "| Model | Mean chrF++ | Failures | Reported cost |",
        "|---|---:|---:|---:|",
    ]
    ranked = sorted(
        payload["models"],
        key=lambda model: payload["cells"][f"{model['key']}_k10"][
            "macro_mean_chrf"
        ],
        reverse=True,
    )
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
            "## Predeclared challenger comparisons against Fable",
            "",
            "| Challenger − Fable | chrF++ effect (95% CI) | Holm p |",
            "|---|---:|---:|",
        ]
    )
    for key, effect in payload["primary_challenger_effects"].items():
        lines.append(
            f"| {labels[key]} − {labels[INCUMBENT]} | "
            f"{effect['mean_difference']:+.2f} "
            f"`[{effect['ci_low']:+.2f}, {effect['ci_high']:+.2f}]` | "
            f"{effect['holm_adjusted_p']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Matched 0 / 3 / 10 anchor curve",
            "",
            "| Model | k=0 | k=3 | k=10 | 3−0 (95% CI) | 10−3 (95% CI) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for model in ranked:
        key = model["key"]
        zero = payload["anchor_cells"][f"{key}_k00"]
        three = payload["anchor_cells"][f"{key}_k03"]
        ten = payload["anchor_cells"][f"{key}_k10"]
        effects = payload["context_effects"][key]
        three_effect = effects["three_minus_zero"]
        ten_effect = effects["ten_minus_three"]
        lines.append(
            f"| {model['label']} | {zero['macro_mean_chrf']:.2f} | "
            f"{three['macro_mean_chrf']:.2f} | {ten['macro_mean_chrf']:.2f} | "
            f"{three_effect['mean_difference']:+.2f} "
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
                "The challenger calls were made after the incumbent calls. Although "
                "the verses and prompts are exactly paired, provider and temporal "
                "drift are not controlled contemporaneously. Confirm any winner on "
                "a new language panel before broad policy."
            ),
            "",
            (
                f"Combined reported API cost: "
                f"${payload['execution']['combined_reported_cost_usd']:.4f}; "
                f"failures: {payload['execution']['combined_failures']} of 240 calls."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("incumbent_run", type=Path)
    parser.add_argument("extension_run", type=Path)
    parser.add_argument("--bootstrap-samples", type=int)
    args = parser.parse_args()
    incumbent_run = args.incumbent_run.expanduser().resolve()
    extension_run = args.extension_run.expanduser().resolve()

    incumbent_manifest = load_manifest(incumbent_run)
    extension_manifest = load_manifest(extension_run)
    incumbent_rows = ANALYSIS.load_rows(incumbent_run)
    extension_rows = ANALYSIS.load_rows(extension_run)
    identity = verify_cross_run_identity(
        incumbent_manifest,
        extension_manifest,
        incumbent_rows,
        extension_rows,
    )
    old_models = list(incumbent_manifest["plan"]["models"])
    new_models = list(extension_manifest["plan"]["models"])
    models = old_models + new_models
    if len({model["key"] for model in models}) != 6:
        raise ValueError("Combined panel must contain six unique model keys")
    rows = incumbent_rows + extension_rows
    plan = extension_manifest["plan"]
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

    context_effects = {}
    successful_context_sensitivity = {}
    for model in models:
        key = model["key"]
        matched = ANALYSIS.context_rows(rows, key)
        context_effects[key] = {
            "three_minus_zero": ANALYSIS.hierarchical_effect(
                matched,
                "k03",
                "k00",
                samples=samples,
                seed=stable_seed(seed, key, "combined-three-minus-zero"),
                practical_margin=margin,
            ),
            "ten_minus_three": ANALYSIS.hierarchical_effect(
                matched,
                "k10",
                "k03",
                samples=samples,
                seed=stable_seed(seed, key, "combined-ten-minus-three"),
                practical_margin=margin,
            ),
            "ten_minus_zero": ANALYSIS.hierarchical_effect(
                matched,
                "k10",
                "k00",
                samples=samples,
                seed=stable_seed(seed, key, "combined-ten-minus-zero"),
                practical_margin=margin,
            ),
        }
        successful = ANALYSIS.successful_context_rows(matched)
        successful_context_sensitivity[key] = {
            "three_minus_zero": ANALYSIS.optional_hierarchical_effect(
                successful,
                "k03",
                "k00",
                samples=samples,
                seed=stable_seed(seed, key, "combined-success-three-minus-zero"),
                practical_margin=margin,
            ),
            "ten_minus_three": ANALYSIS.optional_hierarchical_effect(
                successful,
                "k10",
                "k03",
                samples=samples,
                seed=stable_seed(seed, key, "combined-success-ten-minus-three"),
                practical_margin=margin,
            ),
            "ten_minus_zero": ANALYSIS.optional_hierarchical_effect(
                successful,
                "k10",
                "k00",
                samples=samples,
                seed=stable_seed(seed, key, "combined-success-ten-minus-zero"),
                practical_margin=margin,
            ),
        }

    ten_rows = ANALYSIS.rows_at_count(rows, 10)
    primary = {}
    for model in new_models:
        key = model["key"]
        primary[key] = ANALYSIS.hierarchical_effect(
            ten_rows,
            key,
            INCUMBENT,
            samples=samples,
            seed=stable_seed(seed, key, "challenger-minus-fable"),
            practical_margin=margin,
        )
    adjusted = holm_adjust(
        {
            key: effect["bootstrap_two_sided_p"]
            for key, effect in primary.items()
        }
    )
    for key, value in adjusted.items():
        primary[key]["holm_adjusted_p"] = value

    all_pairwise = {}
    for left, right in itertools.combinations(models, 2):
        name = f"{left['key']}_minus_{right['key']}"
        all_pairwise[name] = ANALYSIS.hierarchical_effect(
            ten_rows,
            left["key"],
            right["key"],
            samples=samples,
            seed=stable_seed(seed, name, "descriptive-six-model-pair"),
            practical_margin=margin,
        )

    successful_primary = {}
    for model in new_models:
        key = model["key"]
        complete = ANALYSIS.successful_pair_rows(ten_rows, key, INCUMBENT)
        successful_primary[key] = ANALYSIS.optional_hierarchical_effect(
            complete,
            key,
            INCUMBENT,
            samples=samples,
            seed=stable_seed(seed, key, "successful-challenger-minus-fable"),
            practical_margin=margin,
        )

    resolved = [
        key
        for key, effect in primary.items()
        if effect["ci_low"] > 0 and effect["holm_adjusted_p"] < 0.05
    ]
    labels = {model["key"]: model["label"] for model in models}
    if resolved:
        best = max(
            resolved,
            key=lambda key: cells[f"{key}_k10"]["macro_mean_chrf"],
        )
        decision = (
            f"{labels[best]} is a resolved challenger to Claude Fable 5 on this "
            "panel. Treat the six-model ranking as a screen and confirm on a new "
            "language panel before replacing the general production policy."
        )
    else:
        decision = (
            "No exact new model resolved above Claude Fable 5 under the frozen "
            "incumbent-comparison rule. Retain Fable as the panel incumbent while "
            "treating close rankings as unresolved."
        )

    payload = {
        "analysis_status": "predeclared incremental six-model panel screen",
        "incumbent_run_id": incumbent_manifest["run_id"],
        "extension_run_id": extension_manifest["run_id"],
        "cross_run_identity": identity,
        "models": models,
        "cells": cells,
        "anchor_cells": anchor_cells,
        "context_effects": context_effects,
        "successful_triplet_context_sensitivity": successful_context_sensitivity,
        "primary_challenger_effects": primary,
        "successful_output_challenger_sensitivity": successful_primary,
        "descriptive_all_pairwise_at_10": all_pairwise,
        "decision": decision,
        "execution": {
            "incumbent_reported_cost_usd": sum(
                float(row["completion"].get("cost") or 0) for row in incumbent_rows
            ),
            "extension_reported_cost_usd": sum(
                float(row["completion"].get("cost") or 0) for row in extension_rows
            ),
            "combined_reported_cost_usd": sum(
                float(row["completion"].get("cost") or 0) for row in rows
            ),
            "incumbent_failures": sum(
                bool(row["completion"].get("error")) for row in incumbent_rows
            ),
            "extension_failures": sum(
                bool(row["completion"].get("error")) for row in extension_rows
            ),
            "combined_failures": sum(
                bool(row["completion"].get("error")) for row in rows
            ),
            "actual_model_counts": dict(
                Counter(row["completion"].get("actual_model") or "<missing>" for row in rows)
            ),
            "provider_counts": dict(
                Counter(row["completion"].get("provider") or "<missing>" for row in rows)
            ),
        },
    }
    output_json = extension_run / "combined-panel-analysis.json"
    output_report = extension_run / "combined-panel-report.md"
    output_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    output_report.write_text(render_report(payload), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
