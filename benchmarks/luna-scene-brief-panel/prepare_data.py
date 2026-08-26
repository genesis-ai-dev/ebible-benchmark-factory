#!/usr/bin/env python3
"""Freeze five shared three-verse spans for the sparse scene-brief panel."""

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
SPAN_LENGTH = 3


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


def _chapter(reference: str) -> str:
    return reference.rsplit(":", 1)[0]


def _eligible(
    start: int,
    *,
    common: set[int],
    source_lines: list[str],
    references: list[str],
    approved: set[int],
    historical_groups: set[str],
    used: set[int],
    min_words: int,
    max_words: int,
) -> bool:
    indices = list(range(start, start + SPAN_LENGTH))
    if used.intersection(indices):
        return False
    if any(index not in common or index in approved for index in indices):
        return False
    chapter = _chapter(references[start])
    for index in indices:
        source = source_lines[index].strip()
        words = len(normalize_text(source).split())
        if not min_words <= words <= max_words:
            return False
        if _chapter(references[index]) != chapter:
            return False
        if normalize_text(source) in historical_groups:
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark", nargs="?", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    benchmark = args.benchmark.expanduser().resolve()
    plan = ResearchPlan.load(benchmark / "plan.yaml")
    data = plan.data
    source = plan.corpus_path("source_file")
    references_path = plan.corpus_path("verse_reference_file")
    assert source is not None and references_path is not None
    corpora = []
    for language in data["language_panel"]:
        target = Path(language["target_file"]).expanduser().resolve()
        corpora.append((language, CorpusPair.load(source, target, references_path)))
    english = corpora[0][1]
    common = set.intersection(*(set(corpus.valid_indices) for _, corpus in corpora))
    min_words = int(data["sampling"]["minimum_source_words"])
    max_words = int(data["sampling"]["maximum_source_words"])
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
    raw_historical = {index for path in prior_files for index in load_index_list(path)}
    historical_groups = {
        normalize_text(english.source_lines[index])
        for index in raw_historical
        if 0 <= index < english.line_count and english.source_lines[index].strip()
    }
    historical_indices = sorted(
        index
        for index in common
        if normalize_text(english.source_lines[index]) in historical_groups
    )
    seed = int(data["sampling"]["seed"])
    used: set[int] = set()
    selected: list[int] = []
    spans = []
    candidate_counts = {}
    for stratum in data["sampling"]["genre_strata"]:
        books = BOOK_STRATA[stratum]
        starts = [
            index
            for index in sorted(common)
            if english.verse_references[index].split()[0] in books
            and _eligible(
                index,
                common=common,
                source_lines=english.source_lines,
                references=english.verse_references,
                approved=approved,
                historical_groups=historical_groups,
                used=used,
                min_words=min_words,
                max_words=max_words,
            )
        ]
        random.Random(stable_seed(seed, "luna-scene-brief-panel", stratum)).shuffle(starts)
        if not starts:
            raise ValueError(f"No eligible shared span in {stratum}")
        start = starts[0]
        indices = list(range(start, start + SPAN_LENGTH))
        used.update(indices)
        selected.extend(indices)
        candidate_counts[stratum] = len(starts)
        spans.append(
            {
                "span_id": f"s{len(spans):02d}",
                "genre": stratum,
                "start_index": start,
                "indices": indices,
                "references": [english.verse_references[index] for index in indices],
                "source_words": [
                    len(normalize_text(english.source_lines[index]).split())
                    for index in indices
                ],
            }
        )
    data_dir = benchmark / "data"
    write_json(data_dir / "evaluation_indices.json", selected)
    write_json(data_dir / "historical_evaluation_indices.json", historical_indices)
    write_json(
        data_dir / "selection_manifest.json",
        {
            "selection_status": "frozen before any panel scene-brief call",
            "selection_seed": seed,
            "policy": (
                "Intersect the eight sparse-panel targets, require 5-30 English "
                "words on every verse, exclude the 600-example pool and every "
                "prior evaluation source group including the Gata' scene-brief "
                "screen, then take one non-overlapping three-verse same-chapter "
                "span per NT genre stratum."
            ),
            "genre_candidate_counts": candidate_counts,
            "spans": spans,
        },
    )
    write_json(
        data_dir / "provenance.json",
        {
            "selection_status": "frozen before any panel scene-brief call",
            "source_file": str(source.resolve()),
            "source_sha256": file_sha256(source),
            "approved_file": str(approved_path),
            "approved_sha256": file_sha256(approved_path),
            "approved_count": len(approved),
            "common_valid_index_count": len(common),
            "raw_historical_index_count": len(raw_historical),
            "historical_common_group_exclusion_count": len(historical_indices),
            "historical_selection_files": [
                {"path": str(path.resolve()), "sha256": file_sha256(path)}
                for path in prior_files
            ],
            "shared_across_all_languages": True,
            "target_text_used_for_selection": False,
            "evaluation_references": [
                english.verse_references[index] for index in selected
            ],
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
    print(json.dumps({"spans": spans, "indices": selected}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
