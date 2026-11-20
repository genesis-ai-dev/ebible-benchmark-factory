#!/usr/bin/env python3
"""Freeze per-language held-out targets (5 per language), approved pool, provenance."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from ebiblebench.corpus import CorpusPair, file_sha256, normalize_text
from ebiblebench.plan import ResearchPlan
from ebiblebench.sampling import stable_seed


BOOK_STRATA = {
    "gospels": {"MAT", "MRK", "LUK", "JHN"},
    "acts": {"ACT"},
    "pauline": {
        "ROM", "1CO", "2CO", "GAL", "EPH", "PHP", "COL", "1TH",
        "2TH", "1TI", "2TI", "TIT", "PHM",
    },
    "general_epistles": {
        "HEB", "JAS", "1PE", "2PE", "1JN", "2JN", "3JN", "JUD",
    },
    "revelation": {"REV"},
}


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_index_list(path: Path) -> list[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("indices")
    if not isinstance(payload, list) or not all(
        isinstance(index, int) and not isinstance(index, bool) for index in payload
    ):
        raise ValueError(f"Expected a JSON integer list: {path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "benchmark", nargs="?", type=Path, default=Path(__file__).parent
    )
    args = parser.parse_args()
    benchmark = args.benchmark.expanduser().resolve()
    plan = ResearchPlan.load(benchmark / "plan.yaml")
    data = plan.data
    source = plan.corpus_path("source_file")
    references = plan.corpus_path("verse_reference_file")
    assert source is not None and references is not None

    corpora = []
    for language in data["language_panel"]:
        target = Path(language["target_file"]).expanduser().resolve()
        corpora.append((language, CorpusPair.load(source, target, references)))

    common = set.intersection(*(set(corpus.valid_indices) for _, corpus in corpora))
    minimum_words = int(data["sampling"].get("minimum_source_words", 4))
    common = {
        index
        for index in common
        if len(normalize_text(corpora[0][1].source_lines[index]).split())
        >= minimum_words
    }

    prior_files = sorted(
        path
        for pattern in ("evaluation_indices.json", "excluded_indices.json")
        for path in benchmark.parent.glob(f"*/data/{pattern}")
        if benchmark not in path.parents
    )
    raw_historical_indices = sorted(
        {index for path in prior_files for index in load_index_list(path)}
    )
    source_lines = corpora[0][1].source_lines
    historical_groups = {
        normalize_text(source_lines[index])
        for index in raw_historical_indices
        if 0 <= index < len(source_lines) and source_lines[index].strip()
    }
    # ExperimentContext requires every fixed exclusion to be valid in the
    # bootstrap target. Store common-panel representatives for every historical
    # normalized source group, including duplicates of an older index.
    historical_indices = sorted(
        index
        for index in common
        if normalize_text(source_lines[index]) in historical_groups
    )

    by_normalized_source: dict[str, list[int]] = defaultdict(list)
    for index in sorted(common):
        normalized = normalize_text(source_lines[index])
        if normalized not in historical_groups:
            by_normalized_source[normalized].append(index)

    seed = int(data["sampling"]["seed"])
    per_language = int(data["sampling"]["verses_per_language"])
    strata = list(data["sampling"]["genre_strata"])
    if per_language != len(strata):
        raise ValueError("One verse per genre stratum per language")
    shuffled_by_stratum = {}
    for stratum in strata:
        books = BOOK_STRATA[stratum]
        groups = sorted(
            group
            for group, indices in by_normalized_source.items()
            if corpora[0][1].verse_references[min(indices)].split()[0] in books
        )
        rng = random.Random(stable_seed(seed, "confirmation-panel", stratum))
        rng.shuffle(groups)
        shuffled_by_stratum[stratum] = groups
    selected_evaluation: list[int] = []
    assignment: dict[str, str] = {}
    selected_groups: set[str] = set()
    stratum_candidates = {stratum: len(groups) for stratum, groups in shuffled_by_stratum.items()}
    for number, (language, _) in enumerate(corpora):
        for stratum in strata:
            # Each language takes the next unused group in each stratum, so no
            # English source is shared across languages.
            chosen = shuffled_by_stratum[stratum][number]
            selected_groups.add(chosen)
            index = min(by_normalized_source[chosen])
            selected_evaluation.append(index)
            assignment[str(index)] = str(language["code"])

    remaining_groups = sorted(set(by_normalized_source).difference(selected_groups))
    rng = random.Random(stable_seed(seed, "confirmation-panel-approved-pool"))
    rng.shuffle(remaining_groups)
    approved_size = int(data["sampling"]["approved_pool_size"])
    if len(remaining_groups) < approved_size:
        raise ValueError(
            f"Need {approved_size} approved groups; found {len(remaining_groups)}"
        )
    approved = sorted(
        min(by_normalized_source[group]) for group in remaining_groups[:approved_size]
    )

    data_dir = benchmark / "data"
    write_json(data_dir / "approved_indices.json", approved)
    write_json(data_dir / "evaluation_indices.json", selected_evaluation)
    write_json(data_dir / "historical_evaluation_indices.json", historical_indices)
    write_json(data_dir / "assignment.json", assignment)

    resource_proxy_path = data_dir / "resource_proxy.json"
    corpus_rows = []
    for language, corpus in corpora:
        corpus_rows.append(
            {
                "code": language["code"],
                "name": language["name"],
                "resource_tier": language["resource_tier"],
                "family": language["family"],
                "macroarea": language["macroarea"],
                "script": language["script"],
                "target_file": str(corpus.target_path),
                "line_count": corpus.line_count,
                "valid_pair_count": corpus.valid_pair_count,
                "target_sha256": file_sha256(corpus.target_path),
            }
        )
    provenance = {
        "selection_status": "frozen before any confirmation-panel-k10 calls",
        "selection_policy": (
            "Intersect all 20 target corpora, require at least four normalized "
            "English words, group exact normalized English duplicates, exclude "
            "every historical evaluation/exclusion group in benchmarks/*/data, "
            "give each language one distinct verse from each of five New "
            "Testament genre strata (no source shared across languages), then "
            "select 600 disjoint approved-example group representatives."
        ),
        "selection_seed": seed,
        "source_file": str(source.resolve()),
        "source_sha256": file_sha256(source),
        "common_valid_index_count": len(common),
        "eligible_unique_source_group_count": len(by_normalized_source),
        "genre_candidate_counts": stratum_candidates,
        "evaluation_count": len(selected_evaluation),
        "evaluation_indices_in_genre_order": selected_evaluation,
        "evaluation_references_in_genre_order": [
            corpora[0][1].verse_references[index] for index in selected_evaluation
        ],
        "shared_across_all_languages": False,
        "assignment_sha256": file_sha256(data_dir / "assignment.json"),
        "approved_count": len(approved),
        "raw_historical_index_count": len(raw_historical_indices),
        "historical_common_group_exclusion_count": len(historical_indices),
        "historical_selection_files": [
            {"path": str(path.resolve()), "sha256": file_sha256(path)}
            for path in prior_files
        ],
        "approved_sha256": file_sha256(data_dir / "approved_indices.json"),
        "evaluation_sha256": file_sha256(data_dir / "evaluation_indices.json"),
        "historical_exclusions_sha256": file_sha256(
            data_dir / "historical_evaluation_indices.json"
        ),
        "resource_proxy_sha256": file_sha256(resource_proxy_path),
        "corpora": corpus_rows,
    }
    write_json(data_dir / "provenance.json", provenance)
    print(json.dumps(provenance, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
