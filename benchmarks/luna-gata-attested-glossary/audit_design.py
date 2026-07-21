#!/usr/bin/env python3
"""Offline prompt and artifact audit for the attested-glossary screen."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.experiment import load_experiment, validate_trials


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

    by_unit = defaultdict(dict)
    for trial in trials:
        by_unit[trial.unit_id][trial.arm] = trial
    if len(by_unit) != 10 or any(
        set(arms) != {"gold_20_fresh", "attested_glossary"}
        for arms in by_unit.values()
    ):
        raise ValueError("Expected ten complete paired units")
    glossary_counts = Counter()
    for unit_id, arms in by_unit.items():
        baseline = arms["gold_20_fresh"]
        treatment = arms["attested_glossary"]
        if baseline.metadata["example_indices"] != treatment.metadata["example_indices"]:
            raise ValueError(f"Few-shot examples differ: {unit_id}")
        base_user = baseline.messages[1].content
        treatment_user = treatment.messages[1].content
        if "Corpus-induced terminology suggestions:" in base_user:
            raise ValueError(f"Glossary leaked into baseline: {unit_id}")
        if treatment_user.count("Corpus-induced terminology suggestions:") != 1:
            raise ValueError(f"Glossary missing or duplicated: {unit_id}")
        if baseline.reference_text in base_user or treatment.reference_text in treatment_user:
            raise ValueError(f"Evaluation target leaked: {unit_id}")
        glossary_counts[int(treatment.metadata["glossary_entry_count"])] += 1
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
                "paired_units": len(by_unit),
                "calls": len(trials),
                "same_twenty_examples": True,
                "only_treatment_difference": "compact_attested_glossary_section",
                "accepted_entries_total": sum(
                    trial.metadata["glossary_entry_count"]
                    for trial in trials
                    if trial.arm == "attested_glossary"
                ),
                "entries_per_unit": dict(glossary_counts),
                "evaluation_targets_in_prompts": 0,
                "validation_warnings": validation["warnings"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
