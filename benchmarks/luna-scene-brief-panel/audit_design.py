#!/usr/bin/env python3
"""Offline panel, span, and prompt audit."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from ebiblebench.corpus import file_sha256, normalize_text
from ebiblebench.experiment import load_experiment, validate_trials
from ebiblebench.prompts import flatten_messages

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "luna-gata-scene-brief"))
from scene import AMBIGUITY_PLACEHOLDER, SCENE_BRIEF_PLACEHOLDER


def _indices(path: Path) -> list[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["indices"] if isinstance(payload, dict) else payload


def main() -> None:
    benchmark = Path(__file__).parent.resolve()
    _, context, trials = load_experiment(benchmark)
    validation = validate_trials(context, trials)
    if validation["errors"]:
        raise ValueError(validation["errors"])
    plan = context.plan.data
    for name, item in plan["frozen_inputs"].items():
        path = (benchmark / item["file"]).resolve()
        if file_sha256(path) != item["sha256"]:
            raise ValueError(f"Frozen input changed: {name}")
    selection = json.loads(
        (benchmark / "data/selection_manifest.json").read_text(encoding="utf-8")
    )
    if len(selection["spans"]) != 5:
        raise ValueError("Expected five spans")
    covered = [index for span in selection["spans"] for index in span["indices"]]
    evaluation = {unit.target_index for unit in context.units}
    if set(covered) != evaluation or len(covered) != 15:
        raise ValueError("Span indices do not match the evaluation set")
    gata_screen = set(
        _indices(benchmark.parent / "luna-gata-scene-brief/data/evaluation_indices.json")
    )
    if evaluation.intersection(gata_screen):
        raise ValueError("Panel spans overlap the Gata' screen")
    if evaluation.intersection(context.approved_pool):
        raise ValueError("Evaluation overlaps the approved pool")

    by_unit = defaultdict(dict)
    for trial in trials:
        by_unit[trial.unit_id][trial.arm] = trial
    if len(by_unit) != 120 or any(set(arms) != {"span_fewshot", "scene_brief"} for arms in by_unit.values()):
        raise ValueError("Expected 120 complete language-verse units")
    languages = {trial.metadata["language_code"] for trial in trials}
    if languages != {row["code"] for row in plan["language_panel"]}:
        raise ValueError("Language panel drifted")
    excluded_sources = {
        normalize_text(context.corpus.source_lines[index])
        for index in context.approved_pool | set(context.evaluation_exclusions)
        if 0 <= index < context.corpus.line_count
    }
    if any(
        normalize_text(context.corpus.source_lines[index]) in excluded_sources
        for index in evaluation
    ):
        raise ValueError("Normalized source leakage")
    for unit_id, arms in by_unit.items():
        if {tuple(trial.metadata["example_indices"]) for trial in arms.values()} != {
            tuple(arms["span_fewshot"].metadata["example_indices"])
        }:
            raise ValueError(f"Examples differ: {unit_id}")
        held_out = arms["span_fewshot"].reference_text
        for trial in arms.values():
            prompt = flatten_messages(trial.messages)
            if len(held_out) >= 12 and held_out in prompt:
                raise ValueError(f"Held-out target leaked into {trial.trial_id}")
        if SCENE_BRIEF_PLACEHOLDER not in flatten_messages(arms["scene_brief"].messages):
            raise ValueError(f"{unit_id} missing scene placeholder")
        if AMBIGUITY_PLACEHOLDER not in flatten_messages(arms["scene_brief"].messages):
            raise ValueError(f"{unit_id} missing ambiguity placeholder")
        if SCENE_BRIEF_PLACEHOLDER in flatten_messages(arms["span_fewshot"].messages):
            raise ValueError("Span prompt contains a scene brief")
    print(json.dumps({"ok": True, "languages": 8, "spans": 5, "units": 120, "trials": 240}, indent=2))


if __name__ == "__main__":
    main()
