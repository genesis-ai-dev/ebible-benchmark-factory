#!/usr/bin/env python3
"""Freeze eight non-overlapping three-verse Gata' spans."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from ebiblebench.alignment import lexical_tokens
from ebiblebench.corpus import CorpusPair, file_sha256, normalize_text
from ebiblebench.sampling import stable_seed


BOOK_STRATA = {
    "gospels": ({"MAT", "MRK", "LUK", "JHN"}, 2),
    "acts": ({"ACT"}, 1),
    "pauline": (
        {
            "ROM", "1CO", "2CO", "GAL", "EPH", "PHP", "COL", "1TH",
            "2TH", "1TI", "2TI", "TIT", "PHM",
        },
        2,
    ),
    "general_epistles": (
        {"HEB", "JAS", "1PE", "2PE", "1JN", "2JN", "3JN", "JUD"},
        2,
    ),
    "revelation": ({"REV"}, 1),
}
SPAN_LENGTH = 3
SEED = 20260825


def _load_indices(path: Path) -> list[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["indices"] if isinstance(payload, dict) else payload


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _chapter(reference: str) -> str:
    return reference.rsplit(":", 1)[0]


def _eligible_span(corpus: CorpusPair, start: int, excluded: set[int], excluded_sources: set[str]) -> bool:
    indices = list(range(start, start + SPAN_LENGTH))
    if max(indices) >= corpus.line_count:
        return False
    if any(index in excluded for index in indices):
        return False
    if any(index not in corpus.valid_index_set for index in indices):
        return False
    chapter = _chapter(corpus.verse_references[start])
    for index in indices:
        source = corpus.source_lines[index].strip()
        words = len(lexical_tokens(source))
        if not 5 <= words <= 30:
            return False
        if _chapter(corpus.verse_references[index]) != chapter:
            return False
        if normalize_text(source) in excluded_sources:
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    benchmark = args.benchmark.expanduser().resolve()
    project = benchmark.parent.parent
    corpus = CorpusPair.load(
        args.corpus_dir / "eng-engULB.txt",
        args.corpus_dir / "gaq-gaq.txt",
        args.corpus_dir / "vref.txt",
    )
    approved_path = benchmark.parent / "luna-language-profile/data/approved_indices.json"
    approved = set(_load_indices(approved_path))
    prior_files = sorted(
        path
        for path in benchmark.parent.glob("*/data/evaluation_indices.json")
        if benchmark not in path.parents
    )
    prior = {index for path in prior_files for index in _load_indices(path)}
    excluded = approved | prior
    excluded_sources = {
        normalize_text(corpus.source_lines[index])
        for index in excluded
        if 0 <= index < corpus.line_count
    }

    selected_indices: list[int] = []
    used = set()
    spans = []
    candidate_counts = {}
    for genre, (books, count) in BOOK_STRATA.items():
        starts = [
            index
            for index in corpus.valid_indices
            if corpus.verse_references[index].split()[0] in books
            and _eligible_span(corpus, index, excluded | used, excluded_sources)
        ]
        random.Random(stable_seed(SEED, "gata-scene-brief", genre)).shuffle(starts)
        chosen = []
        for start in starts:
            span = list(range(start, start + SPAN_LENGTH))
            if used.intersection(span):
                continue
            chosen.append(start)
            used.update(span)
            if len(chosen) == count:
                break
        if len(chosen) != count:
            raise ValueError(f"Could not select {count} spans for {genre}")
        candidate_counts[genre] = len(starts)
        for start in chosen:
            indices = list(range(start, start + SPAN_LENGTH))
            selected_indices.extend(indices)
            spans.append(
                {
                    "span_id": f"s{len(spans):02d}",
                    "genre": genre,
                    "start_index": start,
                    "indices": indices,
                    "references": [corpus.verse_references[index] for index in indices],
                    "source_words": [
                        len(lexical_tokens(corpus.source_lines[index]))
                        for index in indices
                    ],
                }
            )

    data_dir = benchmark / "data"
    _write_json(data_dir / "evaluation_indices.json", selected_indices)
    _write_json(
        data_dir / "selection_manifest.json",
        {
            "selection_status": "frozen before any scene-brief translation call",
            "selection_seed": SEED,
            "policy": (
                "Eight non-overlapping three-verse same-chapter Gata' spans, "
                "genre-stratified. Exclude approved and every prior evaluation "
                "row and normalized source duplicate. Require nonempty English "
                "and Gata' availability on every verse. Do not inspect Gata' "
                "wording or unused neighbor text."
            ),
            "allocation": {genre: count for genre, (_, count) in BOOK_STRATA.items()},
            "span_length": SPAN_LENGTH,
            "eligible_candidate_counts": candidate_counts,
            "spans": spans,
        },
    )
    _write_json(
        data_dir / "provenance.json",
        {
            "selection_status": "frozen before any scene-brief translation call",
            "source_file": str(corpus.source_path),
            "source_sha256": file_sha256(corpus.source_path),
            "target_file": str(corpus.target_path),
            "target_availability_used": True,
            "gata_target_text_used_for_selection": False,
            "source_text_used_for_length_and_duplicate_filter_only": True,
            "approved_file": str(approved_path.relative_to(project)),
            "approved_sha256": file_sha256(approved_path),
            "prior_evaluation_files": [
                {"path": str(path.relative_to(project)), "sha256": file_sha256(path)}
                for path in prior_files
            ],
            "approved_count": len(approved),
            "prior_evaluation_index_count": len(prior),
            "selected_verse_count": len(selected_indices),
            "selected_span_count": len(spans),
        },
    )
    print(json.dumps({"spans": spans, "indices": selected_indices}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
