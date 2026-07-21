#!/usr/bin/env python3
"""Freeze a larger fresh Gata' PEV confirmation sample."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from ebiblebench.alignment import lexical_tokens
from ebiblebench.corpus import CorpusPair, file_sha256, normalize_text
from ebiblebench.sampling import stable_seed


BOOK_STRATA = {
    "gospels": ({"MAT", "MRK", "LUK", "JHN"}, 8),
    "acts": ({"ACT"}, 7),
    "pauline": (
        {
            "ROM", "1CO", "2CO", "GAL", "EPH", "PHP", "COL", "1TH",
            "2TH", "1TI", "2TI", "TIT", "PHM",
        },
        8,
    ),
    "general_epistles": (
        {"HEB", "JAS", "1PE", "2PE", "1JN", "2JN", "3JN", "JUD"},
        7,
    ),
}


def _load_indices(path: Path) -> list[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["indices"] if isinstance(payload, dict) else payload


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _usable(text: str) -> bool:
    return bool(text.strip()) and text.strip() != "<range>"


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
    pev_path = args.corpus_dir / "eng-engPEV.txt"
    pev = pev_path.read_text(encoding="utf-8").splitlines()
    if len(pev) != corpus.line_count:
        raise ValueError("PEV file must align one-to-one by row")
    approved_path = benchmark.parent / "luna-language-profile/data/approved_indices.json"
    historical_path = (
        benchmark.parent / "luna-language-profile/data/historical_evaluation_indices.json"
    )
    approved = set(_load_indices(approved_path))
    prior_files = sorted(
        {
            historical_path,
            *(
                path
                for path in benchmark.parent.glob("*/data/evaluation_indices.json")
                if benchmark not in path.parents
            ),
        }
    )
    prior = {index for path in prior_files for index in _load_indices(path)}
    excluded = approved | prior
    excluded_sources = {
        normalize_text(corpus.source_lines[index])
        for index in excluded
        if 0 <= index < corpus.line_count
    }
    seed = 20260818
    selected = []
    rows = []
    candidate_counts = {}
    for genre, (books, count) in BOOK_STRATA.items():
        candidates = [
            index
            for index in corpus.valid_indices
            if index not in excluded
            and normalize_text(corpus.source_lines[index]) not in excluded_sources
            and 5 <= len(lexical_tokens(corpus.source_lines[index])) <= 30
            and corpus.verse_references[index].split()[0] in books
            and _usable(pev[index])
        ]
        random.Random(stable_seed(seed, "gata-pev-confirmation", genre)).shuffle(candidates)
        chosen = candidates[:count]
        if len(chosen) != count:
            raise ValueError(f"Could not select {count} PEV-complete rows for {genre}")
        candidate_counts[genre] = len(candidates)
        for index in chosen:
            selected.append(index)
            rows.append(
                {
                    "target_index": index,
                    "genre": genre,
                    "reference": corpus.verse_references[index],
                    "source_words": len(lexical_tokens(corpus.source_lines[index])),
                    "source_text": corpus.source_lines[index],
                    "pev_available": True,
                }
            )
    data_dir = benchmark / "data"
    _write_json(data_dir / "evaluation_indices.json", selected)
    _write_json(
        data_dir / "selection_manifest.json",
        {
            "selection_status": "frozen before any PEV confirmation call",
            "selection_seed": seed,
            "policy": (
                "Deterministic random genre-stratified Gata' confirmation sample, "
                "excluding approved and every prior or historical evaluation row "
                "and normalized source duplicate; require a nonempty aligned PEV "
                "row. No PEV content or Gata' target content is inspected."
            ),
            "allocation": {genre: count for genre, (_, count) in BOOK_STRATA.items()},
            "eligible_candidate_counts": candidate_counts,
            "rows": rows,
        },
    )
    _write_json(
        data_dir / "provenance.json",
        {
            "selection_status": "frozen before any PEV confirmation call",
            "source_file": str(corpus.source_path),
            "source_sha256": file_sha256(corpus.source_path),
            "target_file": str(corpus.target_path),
            "target_availability_used": True,
            "gata_target_text_used_for_selection": False,
            "pev_content_used_for_selection": False,
            "pev_availability_used": True,
            "pev_file": str(pev_path),
            "pev_sha256": file_sha256(pev_path),
            "approved_file": str(approved_path.relative_to(project)),
            "approved_sha256": file_sha256(approved_path),
            "prior_evaluation_files": [
                {"path": str(path.relative_to(project)), "sha256": file_sha256(path)}
                for path in prior_files
            ],
            "approved_count": len(approved),
            "prior_evaluation_index_count": len(prior),
            "selected_count": len(selected),
        },
    )
    print(json.dumps({"selected": selected, "rows": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
