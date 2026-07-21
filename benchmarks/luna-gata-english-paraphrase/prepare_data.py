#!/usr/bin/env python3
"""Freeze fresh Gata' units with two aligned English alternate renderings."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from ebiblebench.alignment import lexical_tokens
from ebiblebench.corpus import CorpusPair, file_sha256, normalize_text
from ebiblebench.sampling import stable_seed


BOOK_STRATA = {
    "gospels": ({"MAT", "MRK", "LUK", "JHN"}, 3),
    "acts": ({"ACT"}, 2),
    "pauline": (
        {
            "ROM", "1CO", "2CO", "GAL", "EPH", "PHP", "COL", "1TH",
            "2TH", "1TI", "2TI", "TIT", "PHM",
        },
        3,
    ),
    "general_epistles": (
        {"HEB", "JAS", "1PE", "2PE", "1JN", "2JN", "3JN", "JUD"},
        2,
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
    alternate_paths = {
        "fbv": args.corpus_dir / "eng-engfbv.txt",
        "pev": args.corpus_dir / "eng-engPEV.txt",
    }
    alternates = {
        name: path.read_text(encoding="utf-8").splitlines()
        for name, path in alternate_paths.items()
    }
    if any(len(lines) != corpus.line_count for lines in alternates.values()):
        raise ValueError("English alternate files must align one-to-one by row")
    approved_path = benchmark.parent / "luna-language-profile/data/approved_indices.json"
    approved = set(_load_indices(approved_path))
    historical_path = (
        benchmark.parent / "luna-language-profile/data/historical_evaluation_indices.json"
    )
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
    seed = 20260816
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
            and all(_usable(lines[index]) for lines in alternates.values())
        ]
        random.Random(stable_seed(seed, "gata-english-paraphrase", genre)).shuffle(candidates)
        chosen = candidates[:count]
        if len(chosen) != count:
            raise ValueError(f"Could not select {count} alternate-complete rows for {genre}")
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
                    "fbv_available": True,
                    "pev_available": True,
                }
            )
    data_dir = benchmark / "data"
    _write_json(data_dir / "evaluation_indices.json", selected)
    _write_json(
        data_dir / "selection_manifest.json",
        {
            "selection_status": "frozen before any English-paraphrase translation call",
            "selection_seed": seed,
            "policy": (
                "Deterministic random genre-stratified Gata' sample, excluding "
                "approved and every prior evaluation row and normalized source "
                "duplicate; require nonempty aligned FBV and PEV English rows. "
                "No alternate English content or Gata' target content is inspected."
            ),
            "allocation": {genre: count for genre, (_, count) in BOOK_STRATA.items()},
            "eligible_candidate_counts": candidate_counts,
            "rows": rows,
        },
    )
    _write_json(
        data_dir / "provenance.json",
        {
            "selection_status": "frozen before any English-paraphrase translation call",
            "source_file": str(corpus.source_path),
            "source_sha256": file_sha256(corpus.source_path),
            "target_file": str(corpus.target_path),
            "target_availability_used": True,
            "gata_target_text_used_for_selection": False,
            "alternate_content_used_for_selection": False,
            "alternate_availability_used": True,
            "alternate_files": {
                name: {"path": str(path), "sha256": file_sha256(path)}
                for name, path in alternate_paths.items()
            },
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
