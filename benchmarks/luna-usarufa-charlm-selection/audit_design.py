#!/usr/bin/env python3
"""Audit the fresh Usarufa character-LM selector confirmation."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from ebiblebench.alignment import lexical_tokens
from ebiblebench.corpus import file_sha256, normalize_text
from ebiblebench.experiment import load_experiment, validate_trials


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
    frozen = plan["frozen_inputs"]
    for name, item in frozen.items():
        path = (benchmark / item["file"]).resolve()
        if file_sha256(path) != item["sha256"]:
            raise ValueError(f"Frozen input changed: {name}")

    provenance = json.loads(
        (benchmark / frozen["provenance"]["file"]).resolve().read_text(encoding="utf-8")
    )
    approved = set(_indices((benchmark / frozen["approved_indices"]["file"]).resolve()))
    prior = set()
    for item in provenance["prior_evaluation_files"]:
        path = project / item["path"]
        if file_sha256(path) != item["sha256"]:
            raise ValueError(f"Prior evaluation file changed: {path}")
        prior.update(_indices(path))
    evaluation = {unit.target_index for unit in context.units}
    if len(evaluation) != 12 or evaluation.intersection(approved | prior):
        raise ValueError("Fresh evaluation split overlaps an approved or prior split")
    excluded_sources = {
        normalize_text(context.corpus.source_lines[index])
        for index in approved | prior
        if 0 <= index < context.corpus.line_count
    }
    evaluation_sources = {
        normalize_text(context.corpus.source_lines[index]) for index in evaluation
    }
    if len(evaluation_sources) != 12 or evaluation_sources.intersection(excluded_sources):
        raise ValueError("Normalized source leakage in confirmation split")

    manifest = json.loads(
        (benchmark / frozen["selection_manifest"]["file"]).resolve().read_text(
            encoding="utf-8"
        )
    )
    if {int(row["target_index"]) for row in manifest["rows"]} != evaluation:
        raise ValueError("Selection manifest and evaluation rows differ")
    genres = Counter(row["genre"] for row in manifest["rows"])
    if dict(genres) != manifest["allocation"]:
        raise ValueError("Genre allocation changed")
    for row in manifest["rows"]:
        record = context.corpus.record(int(row["target_index"]))
        if row["source_text"] != record.source or row["reference"] != record.verse_reference:
            raise ValueError("Frozen source-only selection evidence changed")
        if row["source_words"] != len(lexical_tokens(record.source)):
            raise ValueError("Frozen source word count changed")

    selector = plan["selection"]
    if selector != {
        "training_text": "600_approved_target_translations_only",
        "order": 5,
        "alpha": 0.1,
        "normalization": "Unicode_NFC_casefold_collapsed_whitespace",
        "score": "mean_additive_smoothed_log_probability",
        "tie_break": "earliest_candidate",
        "source_used": False,
        "held_out_reference_used": False,
    }:
        raise ValueError("Character-LM selector contract changed")

    by_unit = defaultdict(dict)
    for trial in trials:
        by_unit[trial.unit_id][trial.arm] = trial
    expected = {"candidate_1", "candidate_2", "candidate_3"}
    if len(by_unit) != 12 or any(set(rows) != expected for rows in by_unit.values()):
        raise ValueError("Expected twelve complete candidate trios")
    for unit_id, rows in by_unit.items():
        candidates = [rows[f"candidate_{number}"] for number in (1, 2, 3)]
        if len({candidate.prompt_hash for candidate in candidates}) != 1:
            raise ValueError(f"Candidate prompts differ for {unit_id}")
        if any(
            candidate.model != "openai/gpt-5.6-luna"
            or candidate.reasoning_effort != "none"
            or candidate.temperature is not None
            or candidate.max_tokens != 256
            for candidate in candidates
        ):
            raise ValueError(f"Candidate controls differ for {unit_id}")
    if len(trials) != plan["cost_control"]["planned_api_calls"]:
        raise ValueError("Call count differs from frozen cost plan")
    print(
        json.dumps(
            {
                "status": "passed",
                "fresh_units": len(by_unit),
                "calls": len(trials),
                "genre_allocation": dict(genres),
                "approved_overlap": 0,
                "prior_evaluation_overlap": 0,
                "normalized_source_overlap": 0,
                "identical_prompt_groups": len(by_unit),
                "selector": "approved-target character 5-gram, alpha 0.1",
                "held_out_reference_used_for_selection": False,
                "validation_warnings": validation["warnings"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
