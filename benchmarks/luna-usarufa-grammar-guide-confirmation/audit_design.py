#!/usr/bin/env python3
"""Offline audit of the frozen paired grammar-guide confirmation."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.experiment import load_experiment, validate_trials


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
    parent_config = plan["prompt_parent"]
    parent_path = (benchmark / parent_config["trials_file"]).resolve()
    if file_sha256(parent_path) != parent_config["trials_sha256"]:
        raise ValueError("Frozen parent result changed")
    parent_rows = {
        int(row["metadata"]["target_index"]): row
        for row in (
            json.loads(line)
            for line in parent_path.read_text(encoding="utf-8").splitlines()
            if line
        )
        if row["arm"] == "baseline"
    }

    guide_config = plan["grammar_guide"]
    guide_path = (benchmark / guide_config["file"]).resolve()
    if file_sha256(guide_path) != guide_config["sha256"]:
        raise ValueError("Frozen grammar guide changed")
    guide = guide_path.read_text(encoding="utf-8").strip()

    by_unit = defaultdict(dict)
    for trial in trials:
        by_unit[trial.unit_id][trial.arm] = trial
    if len(by_unit) != 10 or any(set(rows) != {"baseline", "grammar_guide"} for rows in by_unit.values()):
        raise ValueError("Expected ten complete paired units")

    for unit_id, rows in by_unit.items():
        baseline = rows["baseline"]
        treatment = rows["grammar_guide"]
        parent = parent_rows[int(baseline.metadata["target_index"])]
        if baseline.prompt_hash != parent["prompt_hash"]:
            raise ValueError(f"Baseline prompt differs from parent for {unit_id}")
        if baseline.messages[0] != treatment.messages[0]:
            raise ValueError(f"System message differs across arms for {unit_id}")
        if baseline.source_text != treatment.source_text or baseline.reference_text != treatment.reference_text:
            raise ValueError(f"Evaluation material differs across arms for {unit_id}")
        baseline_user = baseline.messages[1].content
        treatment_user = treatment.messages[1].content
        if guide not in treatment_user or guide in baseline_user:
            raise ValueError(f"Guide insertion is invalid for {unit_id}")
        prefix, final = baseline_user.split("Translate this next source verse:\n")
        if not treatment_user.startswith(prefix) or not treatment_user.endswith(
            "Translate this next source verse:\n" + final
        ):
            raise ValueError(f"Treatment changed content outside the guide insertion for {unit_id}")
        if any(
            trial.model != "openai/gpt-5.6-luna"
            or trial.reasoning_effort != "none"
            or trial.temperature is not None
            for trial in (baseline, treatment)
        ):
            raise ValueError(f"Wrong model for {unit_id}")

    payload = {
        "status": "passed",
        "paired_units": len(by_unit),
        "trials": len(trials),
        "baseline_parent_prompts_verified": len(by_unit),
        "guide_only_insertions_verified": len(by_unit),
        "guide_sha256": guide_config["sha256"],
        "randomization": "runner-seeded shuffled call order",
        "validation_warnings": validation["warnings"],
    }
    if payload["trials"] != int(plan["cost_control"]["planned_api_calls"]):
        raise ValueError("Generated call count differs from frozen cost plan")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
