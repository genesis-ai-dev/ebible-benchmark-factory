#!/usr/bin/env python3
"""Offline leakage and identity audit for the oracle Best-of-N screen."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from ebiblebench.corpus import file_sha256, normalize_text
from ebiblebench.experiment import load_experiment, validate_trials
from ebiblebench.prompts import flatten_messages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "benchmark", nargs="?", type=Path, default=Path(__file__).parent
    )
    args = parser.parse_args()
    benchmark = args.benchmark.expanduser().resolve()
    _, context, trials = load_experiment(benchmark)
    report = validate_trials(context, trials)
    if report["errors"]:
        raise ValueError(report["errors"])

    provenance = json.loads((benchmark / "data" / "provenance.json").read_text())
    identities = {
        "evaluation_sha256": benchmark / "data" / "evaluation_indices.json",
        "historical_exclusions_sha256": (
            benchmark / "data" / "historical_evaluation_indices.json"
        ),
        "approved_sha256": context.plan.resolve_path(
            str(context.plan.data["sampling"]["approved_indices_file"])
        ),
    }
    for key, path in identities.items():
        if file_sha256(path) != provenance[key]:
            raise ValueError(f"{path.name} differs from frozen provenance")

    approved_sources = {
        normalize_text(context.corpus.source_lines[index])
        for index in context.approved_pool
    }
    evaluation_sources = {
        normalize_text(context.corpus.source_lines[unit.target_index])
        for unit in context.units
    }
    historical = json.loads(
        (benchmark / "data" / "historical_evaluation_indices.json").read_text()
    )
    historical_sources = {
        normalize_text(context.corpus.source_lines[index])
        for index in historical
        if context.corpus.source_lines[index].strip()
    }
    if approved_sources.intersection(evaluation_sources):
        raise ValueError("Approved and evaluation sources overlap")
    if evaluation_sources.intersection(historical_sources):
        raise ValueError("Evaluation sources duplicate historical exclusions")

    by_unit: dict[str, list] = defaultdict(list)
    reference_mentions = 0
    for trial in trials:
        by_unit[trial.unit_id].append(trial)
        if (
            len(trial.reference_text) >= 12
            and trial.reference_text in flatten_messages(trial.messages)
        ):
            reference_mentions += 1
    if len(by_unit) != 40:
        raise ValueError(f"Expected 40 language-verse units; got {len(by_unit)}")
    for unit_id, unit_trials in by_unit.items():
        arms = [trial.arm for trial in unit_trials]
        if set(arms) != {f"candidate_{number}" for number in range(1, 9)}:
            raise ValueError(f"{unit_id} is missing a candidate arm")
        hashes = {trial.prompt_hash for trial in unit_trials}
        if len(hashes) != 1:
            raise ValueError(f"{unit_id} candidate prompts are not byte-identical")
    print(
        json.dumps(
            {
                "status": "ok",
                "units": len(by_unit),
                "trials": len(trials),
                "reference_text_mentions": reference_mentions,
                "shared_verses": [
                    context.corpus.verse_references[unit.target_index]
                    for unit in context.units
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
