#!/usr/bin/env python3
"""Audit fresh split, frozen expansion gate, and paired prompts."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from ebiblebench.corpus import file_sha256, normalize_text
from ebiblebench.experiment import load_experiment, validate_trials

from prepare_data import content_tokens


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
    pev_path = Path(plan["english_alternate"]["file"])
    if file_sha256(pev_path) != plan["english_alternate"]["sha256"]:
        raise ValueError("PEV corpus changed")
    pev = pev_path.read_text(encoding="utf-8").splitlines()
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
        raise ValueError("Normalized source leakage in gated split")
    selection = json.loads(
        (benchmark / plan["frozen_inputs"]["selection_manifest"]["file"])
        .resolve()
        .read_text(encoding="utf-8")
    )
    genres = Counter(row["genre"] for row in selection["rows"])
    if genres != Counter({genre: 6 for genre in selection["allocation"]}):
        raise ValueError("Genre allocation changed")
    for row in selection["rows"]:
        index = row["target_index"]
        source_count = len(content_tokens(context.corpus.source_lines[index]))
        pev_count = len(content_tokens(pev[index]))
        ratio = pev_count / source_count
        if (
            source_count != row["source_content_words"]
            or pev_count != row["pev_content_words"]
            or abs(ratio - row["pev_expansion_ratio"]) > 1e-12
            or not 2.0 <= ratio < 3.0
        ):
            raise ValueError(f"Expansion gate changed: {row['reference']}")
    by_unit = defaultdict(dict)
    for trial in trials:
        by_unit[trial.unit_id][trial.arm] = trial
    expected_arms = {"gold_20", "pev_paraphrase"}
    if len(by_unit) != 24 or any(set(arms) != expected_arms for arms in by_unit.values()):
        raise ValueError("Expected twenty-four complete paired units")
    for unit_id, arms in by_unit.items():
        if len({tuple(trial.metadata["example_indices"]) for trial in arms.values()}) != 1:
            raise ValueError(f"Few-shot examples differ: {unit_id}")
        if "Additional English meaning reference" in arms["gold_20"].messages[1].content:
            raise ValueError(f"PEV leaked into baseline: {unit_id}")
        prompt = arms["pev_paraphrase"].messages[1].content
        if prompt.count("Additional English meaning reference") != 1:
            raise ValueError(f"PEV missing or duplicated: {unit_id}")
        if arms["pev_paraphrase"].reference_text in prompt:
            raise ValueError(f"Gata' evaluation target leaked: {unit_id}")
        for trial in arms.values():
            if (
                trial.model != "openai/gpt-5.6-luna"
                or trial.reasoning_effort != "none"
                or trial.temperature is not None
                or trial.max_tokens != 768
            ):
                raise ValueError(f"Execution contract changed: {trial.trial_id}")
    if len(trials) != int(plan["cost_control"]["planned_api_calls"]):
        raise ValueError("Call count differs from frozen plan")
    print(
        json.dumps(
            {
                "status": "passed",
                "fresh_paired_units": len(by_unit),
                "calls": len(trials),
                "genre_allocation": dict(genres),
                "approved_overlap": 0,
                "prior_evaluation_overlap": 0,
                "normalized_source_overlap": 0,
                "same_twenty_examples": True,
                "gata_targets_in_prompts": 0,
                "all_units_pass_2_to_3_expansion_gate": True,
                "validation_warnings": validation["warnings"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
