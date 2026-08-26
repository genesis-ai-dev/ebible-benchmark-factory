#!/usr/bin/env python3
"""Offline split, example, and prompt audit."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from ebiblebench.corpus import file_sha256, normalize_text
from ebiblebench.experiment import load_experiment, validate_trials
from ebiblebench.prompts import flatten_messages

import sys

sys.path.insert(0, str(Path(__file__).parent))
from scene import AMBIGUITY_PLACEHOLDER, SCENE_BRIEF_PLACEHOLDER


ARMS = {"cell_fewshot", "span_fewshot", "scene_brief"}


def _indices(path: Path) -> list[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["indices"] if isinstance(payload, dict) else payload


def main() -> None:
    benchmark = Path(__file__).parent.resolve()
    project = benchmark.parent.parent
    _, context, trials = load_experiment(benchmark)
    validation = validate_trials(context, trials)
    if validation["errors"]:
        raise ValueError(validation["errors"])
    plan = context.plan.data
    for name, item in plan["frozen_inputs"].items():
        path = (benchmark / item["file"]).resolve()
        if file_sha256(path) != item["sha256"]:
            raise ValueError(f"Frozen input changed: {name}")
    provenance = json.loads(
        (benchmark / plan["frozen_inputs"]["provenance"]["file"])
        .resolve()
        .read_text(encoding="utf-8")
    )
    prior = set()
    for item in provenance["prior_evaluation_files"]:
        path = project / item["path"]
        if file_sha256(path) != item["sha256"]:
            raise ValueError(f"Prior evaluation file changed: {path}")
        prior.update(_indices(path))
    approved = set(context.approved_pool)
    evaluation = {unit.target_index for unit in context.units}
    if evaluation.intersection(approved | prior):
        raise ValueError("Fresh evaluation rows overlap approved or prior rows")
    excluded_sources = {
        normalize_text(context.corpus.source_lines[index])
        for index in approved | prior
        if 0 <= index < context.corpus.line_count
    }
    evaluation_sources = {
        normalize_text(context.corpus.source_lines[index]) for index in evaluation
    }
    if len(evaluation_sources) != 24 or evaluation_sources.intersection(excluded_sources):
        raise ValueError("Normalized source leakage in fresh split")

    selection = json.loads(
        (benchmark / plan["frozen_inputs"]["selection_manifest"]["file"])
        .resolve()
        .read_text(encoding="utf-8")
    )
    expected = Counter(selection["allocation"])
    genres = Counter(span["genre"] for span in selection["spans"])
    if genres != expected:
        raise ValueError("Genre allocation changed")
    covered = [index for span in selection["spans"] for index in span["indices"]]
    if set(covered) != evaluation or len(covered) != 24:
        raise ValueError("Span indices do not match the evaluation set")
    if len(set(covered)) != 24:
        raise ValueError("Spans overlap")

    by_unit = defaultdict(dict)
    for trial in trials:
        by_unit[trial.unit_id][trial.arm] = trial
    if len(by_unit) != 24 or any(set(arms) != ARMS for arms in by_unit.values()):
        raise ValueError("Expected 24 complete paired units")

    by_span = defaultdict(list)
    for trial in trials:
        if trial.arm == "cell_fewshot":
            by_span[trial.metadata["span_id"]].append(trial)
    if len(by_span) != 8:
        raise ValueError("Expected eight spans")

    for unit_id, arms in by_unit.items():
        example_sets = {tuple(trial.metadata["example_indices"]) for trial in arms.values()}
        if len(example_sets) != 1:
            raise ValueError(f"Few-shot examples differ: {unit_id}")
        held_out = arms["cell_fewshot"].reference_text
        for trial in arms.values():
            prompt = flatten_messages(trial.messages)
            if held_out and len(held_out) >= 12 and held_out in prompt:
                raise ValueError(f"Held-out target leaked into {trial.trial_id}")
            if trial.arm == "scene_brief":
                if SCENE_BRIEF_PLACEHOLDER not in prompt or AMBIGUITY_PLACEHOLDER not in prompt:
                    raise ValueError(f"{trial.trial_id} is missing the scene placeholders")
            if trial.arm == "span_fewshot" and SCENE_BRIEF_PLACEHOLDER in prompt:
                raise ValueError("Span few-shot unexpectedly contains a scene brief")
        siblings = {
            context.corpus.source_lines[index].strip()
            for index in arms["span_fewshot"].metadata["span_indices"]
        }
        span_prompt = flatten_messages(arms["span_fewshot"].messages)
        if any(source not in span_prompt for source in siblings):
            raise ValueError(f"Span prompt dropped a sibling source: {unit_id}")
        cell_prompt = flatten_messages(arms["cell_fewshot"].messages)
        other = siblings.difference({arms["cell_fewshot"].source_text})
        if any(source in cell_prompt for source in other):
            raise ValueError(f"Cell prompt saw sibling sources: {unit_id}")

    print(json.dumps({"ok": True, "spans": 8, "verses": 24, "trials": 72}, indent=2))


if __name__ == "__main__":
    main()
