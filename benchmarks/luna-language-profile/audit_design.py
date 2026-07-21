#!/usr/bin/env python3
"""Offline audit for the frozen Luna language capability profile."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from ebiblebench.corpus import CorpusPair, file_sha256, normalize_text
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

    plan = context.plan.data
    data_dir = benchmark / "data"
    provenance = json.loads((data_dir / "provenance.json").read_text())
    identities = {
        "approved_sha256": data_dir / "approved_indices.json",
        "evaluation_sha256": data_dir / "evaluation_indices.json",
        "historical_exclusions_sha256": data_dir / "historical_evaluation_indices.json",
        "resource_proxy_sha256": data_dir / "resource_proxy.json",
    }
    for key, path in identities.items():
        if file_sha256(path) != provenance[key]:
            raise ValueError(f"{path.name} differs from frozen provenance")

    resource = json.loads((data_dir / "resource_proxy.json").read_text())
    panel = list(plan["language_panel"])
    proxy_by_code = {row["code"]: row for row in resource["languages"]}
    if set(proxy_by_code) != {row["code"] for row in panel}:
        raise ValueError("Resource proxy and panel ISO codes differ")
    for language in panel:
        proxy = proxy_by_code[language["code"]]
        for key in ("tier", "wikipedia_project", "wikipedia_articles", "flores200_code"):
            plan_key = "resource_tier" if key == "tier" else key
            if proxy[key] != language.get(plan_key):
                raise ValueError(f"Resource metadata mismatch for {language['code']}: {key}")

    approved_sources = {
        normalize_text(context.corpus.source_lines[index])
        for index in context.approved_pool
    }
    evaluation_sources = {
        normalize_text(context.corpus.source_lines[unit.target_index])
        for unit in context.units
    }
    historical = json.loads(
        (data_dir / "historical_evaluation_indices.json").read_text()
    )
    historical_sources = {
        normalize_text(context.corpus.source_lines[index])
        for index in historical
        if context.corpus.source_lines[index].strip()
    }
    if approved_sources.intersection(evaluation_sources):
        raise ValueError("Approved and evaluation normalized sources overlap")
    if evaluation_sources.intersection(historical_sources):
        raise ValueError("New evaluations duplicate historical evaluation sources")

    expected_codes = {row["code"] for row in panel}
    expected_tiers = Counter(row["resource_tier"] for row in panel)
    if expected_tiers != Counter({"sparse": 8, "moderate": 6, "broad": 6}):
        raise ValueError(f"Wrong tier allocation: {expected_tiers}")

    by_language: dict[str, list] = defaultdict(list)
    by_source: dict[str, list] = defaultdict(list)
    retrieval_by_source: dict[str, set[tuple[int, ...]]] = defaultdict(set)
    references_by_source: dict[str, set[str]] = defaultdict(set)
    sources_by_source: dict[str, set[str]] = defaultdict(set)
    corpora = {}
    source_path = context.plan.corpus_path("source_file")
    vref_path = context.plan.corpus_path("verse_reference_file")
    assert source_path is not None and vref_path is not None
    for language in panel:
        corpora[language["code"]] = CorpusPair.load(
            source_path, Path(language["target_file"]), vref_path
        )

    for trial in trials:
        metadata = trial.metadata
        code = str(metadata["language_code"])
        source_block = str(metadata["source_block_id"])
        if code not in expected_codes:
            raise ValueError(f"Unexpected language in {trial.trial_id}")
        if trial.arm != "luna56" or trial.model != "openai/gpt-5.6-luna":
            raise ValueError(f"Wrong model arm in {trial.trial_id}")
        if trial.reasoning_effort != "none" or trial.temperature is not None:
            raise ValueError(f"Wrong inference policy in {trial.trial_id}")
        expected_cap = (
            int(plan["execution"]["max_tokens"])
            if metadata["target_script"] == "Latin"
            else int(plan["execution"]["non_latin_max_tokens"])
        )
        if trial.max_tokens != expected_cap:
            raise ValueError(f"Wrong completion cap in {trial.trial_id}")
        examples = tuple(int(index) for index in metadata["example_indices"])
        if len(examples) != 20 or len(set(examples)) != 20:
            raise ValueError(f"Wrong examples in {trial.trial_id}")
        if set(examples).difference(context.approved_pool):
            raise ValueError(f"Unapproved example in {trial.trial_id}")
        if int(metadata["target_index"]) in examples:
            raise ValueError(f"Evaluation leakage in {trial.trial_id}")
        if trial.source_text not in flatten_messages(trial.messages):
            raise ValueError(f"Final source missing in {trial.trial_id}")
        localized_targets = [
            corpora[code].target_lines[index].strip() for index in examples
        ]
        prompt = flatten_messages(trial.messages)
        if not all(target in prompt for target in localized_targets):
            raise ValueError(f"Localized gold example missing in {trial.trial_id}")

        by_language[code].append(trial)
        by_source[source_block].append(trial)
        retrieval_by_source[source_block].add(examples)
        references_by_source[source_block].add(str(metadata["verse_reference"]))
        sources_by_source[source_block].add(trial.source_text)

    if len(trials) != 100 or {trial.arm for trial in trials} != {"luna56"}:
        raise ValueError("Expected exactly 100 one-arm Luna trials")
    if set(by_language) != expected_codes or any(
        len(rows) != 5 for rows in by_language.values()
    ):
        raise ValueError("Every panel language must receive all five sources")
    if len(by_source) != 5 or any(len(rows) != 20 for rows in by_source.values()):
        raise ValueError("Every source must be shared across all 20 languages")
    if any(len(values) != 1 for values in retrieval_by_source.values()):
        raise ValueError("Retrieval indices differ across languages")
    if any(len(values) != 1 for values in references_by_source.values()):
        raise ValueError("Verse references differ across languages")
    if any(len(values) != 1 for values in sources_by_source.values()):
        raise ValueError("English sources differ across languages")

    smoke = sorted(trials, key=lambda trial: trial.unit_id)[:3]
    smoke_cells = [
        (row.metadata["shared_verse_slot"], row.metadata["language_code"], row.metadata["resource_tier"])
        for row in smoke
    ]
    if smoke_cells != [
        (1, "aii", "sparse"),
        (1, "ben", "moderate"),
        (1, "jpn", "broad"),
    ]:
        raise ValueError(f"Unexpected smoke cells: {smoke_cells}")

    payload = {
        "status": "passed",
        "languages": len(expected_codes),
        "resource_tiers": dict(expected_tiers),
        "language_families": len({row["family"] for row in panel}),
        "macroareas": sorted({row["macroarea"] for row in panel}),
        "scripts": sorted({row["script"] for row in panel}),
        "shared_source_verses": len(by_source),
        "trials": len(trials),
        "smoke_calls": 3,
        "approved_examples_checked": sum(
            len(trial.metadata["example_indices"]) for trial in trials
        ),
        "historical_indices_excluded": len(historical),
        "validation_warnings": report["warnings"],
    }
    if payload["trials"] != int(plan["cost_control"]["planned_api_calls"]):
        raise ValueError("Generated calls differ from frozen cost plan")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
