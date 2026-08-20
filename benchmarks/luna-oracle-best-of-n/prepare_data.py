#!/usr/bin/env python3
"""Freeze shared verses and historical exclusions for the oracle BoN screen."""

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
    source_lines = corpora[0][1].source_lines
    common = {
        index
        for index in common
        if len(normalize_text(source_lines[index]).split()) >= minimum_words
    }

    approved_path = plan.resolve_path(str(data["sampling"]["approved_indices_file"]))
    approved = set(load_index_list(approved_path))
    prior_files = sorted(
        {
            approved_path,
            *(
                path
                for pattern in ("evaluation_indices.json", "excluded_indices.json")
                for path in benchmark.parent.glob(f"*/data/{pattern}")
                if benchmark not in path.parents
            ),
        }
    )
    raw_historical = {
        index for path in prior_files for index in load_index_list(path)
    }
    historical_groups = {
        normalize_text(source_lines[index])
        for index in raw_historical
        if 0 <= index < len(source_lines) and source_lines[index].strip()
    }
    historical_indices = sorted(
        index
        for index in common
        if normalize_text(source_lines[index]) in historical_groups
    )

    by_normalized_source: dict[str, list[int]] = defaultdict(list)
    for index in sorted(common):
        normalized = normalize_text(source_lines[index])
        if normalized not in historical_groups and index not in approved:
            by_normalized_source[normalized].append(index)

    seed = int(data["sampling"]["seed"])
    selected = []
    selected_groups = set()
    stratum_candidates = {}
    rows = []
    for stratum in data["sampling"]["genre_strata"]:
        books = BOOK_STRATA[stratum]
        groups = [
            group
            for group, indices in by_normalized_source.items()
            if corpora[0][1].verse_references[min(indices)].split()[0] in books
        ]
        rng = random.Random(stable_seed(seed, "luna-oracle-best-of-n", stratum))
        rng.shuffle(groups)
        if not groups:
            raise ValueError(f"No eligible shared source in genre stratum {stratum}")
        chosen = groups[0]
        selected_groups.add(chosen)
        index = min(by_normalized_source[chosen])
        selected.append(index)
        stratum_candidates[stratum] = len(groups)
        rows.append(
            {
                "target_index": index,
                "genre": stratum,
                "reference": corpora[0][1].verse_references[index],
                "source_words": len(normalize_text(source_lines[index]).split()),
                "source_text": source_lines[index],
            }
        )

    data_dir = benchmark / "data"
    write_json(data_dir / "evaluation_indices.json", selected)
    write_json(data_dir / "historical_evaluation_indices.json", historical_indices)
    write_json(
        data_dir / "selection_manifest.json",
        {
            "selection_status": "frozen before any oracle best-of-n call",
            "selection_seed": seed,
            "policy": (
                "Intersect the eight sparse-panel targets, require four English "
                "words, exclude the frozen 600-example approved pool and every "
                "prior evaluation or exclusion source group, then take one "
                "deterministic shared verse from each of five NT genre strata."
            ),
            "genre_candidate_counts": stratum_candidates,
            "rows": rows,
        },
    )
    write_json(
        data_dir / "provenance.json",
        {
            "selection_status": "frozen before any oracle best-of-n call",
            "source_file": str(source.resolve()),
            "source_sha256": file_sha256(source),
            "approved_file": str(approved_path),
            "approved_sha256": file_sha256(approved_path),
            "approved_count": len(approved),
            "common_valid_index_count": len(common),
            "eligible_unique_source_group_count": len(by_normalized_source),
            "raw_historical_index_count": len(raw_historical),
            "historical_common_group_exclusion_count": len(historical_indices),
            "historical_selection_files": [
                {"path": str(path.resolve()), "sha256": file_sha256(path)}
                for path in prior_files
            ],
            "evaluation_sha256": file_sha256(data_dir / "evaluation_indices.json"),
            "historical_exclusions_sha256": file_sha256(
                data_dir / "historical_evaluation_indices.json"
            ),
            "evaluation_references": [
                corpora[0][1].verse_references[index] for index in selected
            ],
            "shared_across_all_languages": True,
            "target_text_used_for_selection": False,
            "corpora": [
                {
                    "code": language["code"],
                    "name": language["name"],
                    "script": language["script"],
                    "target_file": str(corpus.target_path),
                    "valid_pair_count": corpus.valid_pair_count,
                    "target_sha256": file_sha256(corpus.target_path),
                }
                for language, corpus in corpora
            ],
        },
    )
    print(json.dumps({"selected": selected, "rows": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
