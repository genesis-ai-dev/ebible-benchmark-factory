#!/usr/bin/env python3
"""Validate the frozen panel and raw-prompt construction before execution."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from ebiblebench.agent_harness import sha256_file

from study import HERE, PROTOCOL, build_raw_trials, load_plan, resolve_path


def main() -> None:
    plan = load_plan()
    panel = plan["language_panel"]
    tiers = Counter(row["resource_tier"] for row in panel)
    if tiers != Counter({"sparse": 8, "moderate": 2, "broad": 2}):
        raise ValueError(f"Wrong resource allocation: {tiers}")
    if len({row["family"] for row in panel}) < 9:
        raise ValueError("Language-family coverage unexpectedly narrow")
    source_path = resolve_path(plan["corpus"]["source_file"])
    vref_path = resolve_path(plan["corpus"]["verse_reference_file"])
    source = source_path.read_text(encoding="utf-8").splitlines()
    vrefs = vref_path.read_text(encoding="utf-8").splitlines()
    targets = {
        row["code"]: resolve_path(plan["corpus"]["target_files"][row["code"]])
        .read_text(encoding="utf-8")
        .splitlines()
        for row in panel
    }
    historical = set(
        json.loads(
            (HERE / plan["frozen_panel"]["historical_exclusion_file"]).resolve().read_text()
        )
    )
    historical.update(
        json.loads(
            (HERE / plan["frozen_panel"]["current_profile_exclusion_file"]).resolve().read_text()
        )
    )
    bands = [(8, 13), (14, 20), (21, 32)]
    generator = random.Random(int(plan["frozen_panel"]["selection_seed"]))
    reproduced = []
    for low, high in bands:
        eligible = [
            index
            for index, text in enumerate(source)
            if index >= 23145
            and index not in historical
            and low <= len(text.split()) <= high
            and all(
                index < len(lines)
                and lines[index].strip()
                and not lines[index].lstrip().startswith("<")
                for lines in targets.values()
            )
        ]
        reproduced.append(generator.choice(eligible))
    frozen = [int(value) for value in plan["frozen_panel"]["target_indices"]]
    if reproduced != frozen:
        raise ValueError(f"Selection no longer reproduces: {reproduced} != {frozen}")
    if [vrefs[index] for index in frozen] != plan["frozen_panel"]["verse_references"]:
        raise ValueError("Verse-reference labels changed")

    trials = build_raw_trials(plan)
    expected_units = {
        (row["code"], index + 1)
        for row in panel
        for index in frozen
    }
    observed_units = {
        (trial.metadata["language_code"], int(trial.line_number or 0))
        for trial in trials
    }
    if observed_units != expected_units or len(trials) != 36:
        raise ValueError("Raw trial panel is not the frozen 12 by 3 design")
    for trial in trials:
        visible = "\n".join(message.content for message in trial.messages)
        if trial.reference_text in visible:
            raise ValueError(f"Reference leak in {trial.trial_id}")
        if len(trial.metadata["example_indices"]) != 10:
            raise ValueError(f"Wrong example count in {trial.trial_id}")
        if int(trial.metadata["target_index"]) in trial.metadata["example_indices"]:
            raise ValueError(f"Held-out row retrieved in {trial.trial_id}")

    payload = {
        "status": "passed",
        "languages": len(panel),
        "language_families": len({row["family"] for row in panel}),
        "resource_tiers": dict(tiers),
        "shared_target_indices": frozen,
        "shared_verse_references": [vrefs[index] for index in frozen],
        "raw_trials": len(trials),
        "reference_leaks": 0,
        "retrieved_examples_per_trial": 10,
        "plan_sha256": sha256_file(HERE / "plan.yaml"),
        "protocol_sha256": sha256_file(PROTOCOL),
        "input_files": {
            "source": {"path": str(source_path), "sha256": sha256_file(source_path)},
            "vref": {"path": str(vref_path), "sha256": sha256_file(vref_path)},
            "targets": {
                code: {
                    "path": str(resolve_path(plan["corpus"]["target_files"][code])),
                    "sha256": sha256_file(
                        resolve_path(plan["corpus"]["target_files"][code])
                    ),
                }
                for code in targets
            },
        },
    }
    (HERE / "design_audit.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
