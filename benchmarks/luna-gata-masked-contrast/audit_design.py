#!/usr/bin/env python3
"""Offline split, evidence, and prompt audit for masked contrasts."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from ebiblebench.alignment import lexical_tokens
from ebiblebench.corpus import file_sha256, normalize_text
from ebiblebench.experiment import load_experiment, validate_trials


def _indices(path: Path) -> list[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["indices"] if isinstance(payload, dict) else payload


def _contains(text: str, phrase: str) -> bool:
    tokens = lexical_tokens(text)
    focus = lexical_tokens(phrase)
    width = len(focus)
    return any(
        tuple(tokens[start : start + width]) == focus
        for start in range(0, len(tokens) - width + 1)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark", nargs="?", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    benchmark = args.benchmark.expanduser().resolve()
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
    project = benchmark.parent.parent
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
    if len(evaluation_sources) != 10 or evaluation_sources.intersection(excluded_sources):
        raise ValueError("Normalized source leakage in evaluation split")

    selection = json.loads(
        (benchmark / plan["frozen_inputs"]["selection_manifest"]["file"])
        .resolve()
        .read_text(encoding="utf-8")
    )
    genres = Counter(row["genre"] for row in selection["rows"])
    if genres != Counter({genre: 2 for genre in selection["allocation"]}):
        raise ValueError("Genre allocation changed")
    if {int(row["target_index"]) for row in selection["rows"]} != evaluation:
        raise ValueError("Selection manifest differs from evaluation indices")
    for row in selection["rows"]:
        record = context.corpus.record(int(row["target_index"]))
        if (
            row["source_text"] != record.source
            or row["reference"] != record.verse_reference
            or int(row["source_words"]) != len(lexical_tokens(record.source))
            or int(row["evidence_count"]) != 3
        ):
            raise ValueError("Frozen source-only selection evidence changed")

    by_unit = defaultdict(dict)
    for trial in trials:
        by_unit[trial.unit_id][trial.arm] = trial
    expected_arms = {"gold_20", "gold_26", "masked_contrast"}
    if len(by_unit) != 10 or any(set(unit) != expected_arms for unit in by_unit.values()):
        raise ValueError("Expected ten complete three-arm units")
    prompt_row_counts = Counter()
    for unit_id, arms in by_unit.items():
        twenty = arms["gold_20"]
        control = arms["gold_26"]
        treatment = arms["masked_contrast"]
        twenty_indices = list(twenty.metadata["example_indices"])
        control_indices = list(control.metadata["example_indices"])
        treatment_indices = list(treatment.metadata["example_indices"])
        if control_indices[:20] != twenty_indices or len(control_indices) != 26:
            raise ValueError(f"Ordinary retrieval is not a nested 20/26 prefix: {unit_id}")
        if treatment_indices[:20] != twenty_indices or len(treatment_indices) != 26:
            raise ValueError(f"Contrast treatment does not contain 20+6 rows: {unit_id}")
        if len(set(treatment_indices)) != 26:
            raise ValueError(f"Contrast rows are not unique: {unit_id}")
        evidence = treatment.metadata["masked_contrast_evidence"]
        if len(evidence) != 3:
            raise ValueError(f"Wrong contrast-pair count: {unit_id}")
        for row in evidence:
            if row["positive_index"] in twenty_indices or row["negative_index"] in twenty_indices:
                raise ValueError(f"Contrast row duplicates baseline: {unit_id}")
            if not _contains(row["positive_source"], row["focus"]):
                raise ValueError(f"Focus absent from positive source: {unit_id}")
            if _contains(row["negative_source"], row["focus"]):
                raise ValueError(f"Focus present in negative source: {unit_id}")
            highlighted = re.findall(r"\*(.*?)\*", treatment.messages[1].content)
            if lexical_tokens(row["focus"]) not in {
                lexical_tokens(span) for span in highlighted
            }:
                raise ValueError(f"Focus is not highlighted: {unit_id}")
        if treatment.reference_text in treatment.messages[1].content:
            raise ValueError(f"Gold evaluation target leaked into prompt: {unit_id}")
        for trial in arms.values():
            if (
                trial.model != "openai/gpt-5.6-luna"
                or trial.reasoning_effort != "none"
                or trial.temperature is not None
                or trial.max_tokens != 768
            ):
                raise ValueError(f"Execution contract changed: {trial.trial_id}")
            prompt_row_counts[int(trial.metadata["parallel_context_rows"])] += 1

    if len(trials) != int(plan["cost_control"]["planned_api_calls"]):
        raise ValueError("Generated call count differs from frozen cost plan")
    print(
        json.dumps(
            {
                "status": "passed",
                "language": "Gata'",
                "fresh_units": len(by_unit),
                "trials": len(trials),
                "genre_allocation": dict(genres),
                "approved_overlap": 0,
                "prior_evaluation_overlap": 0,
                "normalized_source_overlap": 0,
                "contrast_pairs_per_unit": 3,
                "equal_parallel_rows_control_and_treatment": True,
                "source_only_pair_selection": provenance["target_text_used_for_selection"] is False,
                "prompt_parallel_row_counts": dict(prompt_row_counts),
                "validation_warnings": validation["warnings"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
