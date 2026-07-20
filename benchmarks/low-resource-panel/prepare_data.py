#!/usr/bin/env python3
"""Freeze outcome-independent indices and corpus provenance for the panel."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from ebiblebench.corpus import CorpusPair, file_sha256, normalize_text
from ebiblebench.plan import ResearchPlan
from ebiblebench.sampling import stable_seed


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "benchmark",
        nargs="?",
        type=Path,
        default=Path(__file__).parent,
    )
    args = parser.parse_args()
    benchmark = args.benchmark.expanduser().resolve()
    plan = ResearchPlan.load(benchmark / "plan.yaml")
    data = plan.data
    source = plan.corpus_path("source_file")
    references = plan.corpus_path("verse_reference_file")
    assert source is not None

    corpora = []
    for language in data["language_panel"]:
        target = Path(language["target_file"]).expanduser().resolve()
        corpora.append((language, CorpusPair.load(source, target, references)))

    common = set.intersection(
        *(set(corpus.valid_indices) for _, corpus in corpora)
    )
    minimum_words = int(data["sampling"].get("minimum_source_words", 4))
    common = {
        index
        for index in common
        if len(normalize_text(corpora[0][1].source_lines[index]).split())
        >= minimum_words
    }

    by_normalized_source: dict[str, list[int]] = defaultdict(list)
    for index in sorted(common):
        normalized = normalize_text(corpora[0][1].source_lines[index])
        by_normalized_source[normalized].append(index)
    unique_source_groups = sorted(by_normalized_source)
    rng = random.Random(
        stable_seed(int(data["sampling"]["seed"]), "low-resource-source-groups")
    )
    rng.shuffle(unique_source_groups)

    approved_size = int(data["sampling"]["approved_pool_size"])
    evaluation_size = int(data["sampling"]["sample_size"])
    required = approved_size + evaluation_size
    if len(unique_source_groups) < required:
        raise ValueError(
            f"Need {required} unique common source rows; found {len(unique_source_groups)}"
        )
    selected_groups = unique_source_groups[:required]
    representatives = [min(by_normalized_source[group]) for group in selected_groups]
    approved = sorted(representatives[:approved_size])
    # Preserve the seeded shuffled order: build_trials assigns consecutive
    # chunks to panel languages, so sorting here would confound language with
    # canonical Bible position.
    evaluation = representatives[approved_size:]

    write_json(benchmark / "data" / "approved_indices.json", approved)
    write_json(benchmark / "data" / "evaluation_indices.json", evaluation)

    source_hash = file_sha256(source)
    corpus_rows = []
    for language, corpus in corpora:
        corpus_rows.append(
            {
                "code": language["code"],
                "name": language["name"],
                "family": language["family"],
                "macroarea": language["macroarea"],
                "script": language["script"],
                "target_file": str(corpus.target_path),
                "line_count": corpus.line_count,
                "valid_pair_count": corpus.valid_pair_count,
                "source_sha256": source_hash,
                "target_sha256": file_sha256(corpus.target_path),
            }
        )
    verses_per_language = int(data["sampling"]["verses_per_language"])
    evaluation_assignment = {
        language["code"]: evaluation[
            number * verses_per_language : (number + 1) * verses_per_language
        ]
        for number, language in enumerate(data["language_panel"])
    }
    provenance = {
        "selection_status": "frozen before any panel model calls",
        "selection_policy": (
            "Intersect all panel corpora, require at least four normalized English "
            "words, group exact normalized English duplicates, deterministically "
            "shuffle groups, assign 600 group representatives to the approved pool, "
            "then assign 24 disjoint representatives in shuffled order as three "
            "independent verses per panel language. The first verse for each "
            "language is the matched 0/3/10 anchor."
        ),
        "selection_seed": int(data["sampling"]["seed"]),
        "source_file": str(source.resolve()),
        "source_sha256": source_hash,
        "common_valid_index_count": len(common),
        "unique_common_source_group_count": len(unique_source_groups),
        "approved_count": len(approved),
        "evaluation_count": len(evaluation),
        "evaluation_assignment": evaluation_assignment,
        "approved_sha256": file_sha256(
            benchmark / "data" / "approved_indices.json"
        ),
        "evaluation_sha256": file_sha256(
            benchmark / "data" / "evaluation_indices.json"
        ),
        "external_resource_gate": {
            "rule": "Every panel ISO code is absent from FLORES-200.",
            "source": data["external_provenance"]["flores200_url"],
            "source_sha256": data["external_provenance"][
                "flores200_readme_sha256"
            ],
            "checked_iso_codes": [
                language["code"] for language in data["language_panel"]
            ],
        },
        "linguistic_metadata": {
            "source": data["external_provenance"]["glottolog_url"],
            "source_sha256": data["external_provenance"][
                "glottolog_languages_sha256"
            ],
        },
        "corpora": corpus_rows,
    }
    write_json(benchmark / "data" / "provenance.json", provenance)
    print(json.dumps(provenance, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
