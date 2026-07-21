#!/usr/bin/env python3
"""Freeze fresh units under the outcome-discovered moderate-PEV gate."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from ebiblebench.alignment import lexical_tokens
from ebiblebench.corpus import CorpusPair, file_sha256, normalize_text
from ebiblebench.sampling import stable_seed


BOOK_STRATA = {
    "gospels": {"MAT", "MRK", "LUK", "JHN"},
    "acts": {"ACT"},
    "pauline": {
        "ROM", "1CO", "2CO", "GAL", "EPH", "PHP", "COL", "1TH",
        "2TH", "1TI", "2TI", "TIT", "PHM",
    },
    "general_epistles": {"HEB", "JAS", "1PE", "2PE", "1JN", "2JN", "3JN", "JUD"},
}
ALLOCATION = {genre: 6 for genre in BOOK_STRATA}
STOPWORDS = frozenset(
    "a an and are as at be been but by do does even for from had has have he "
    "her him his i if in into is it its just may me must my no not of on only "
    "or our she should so than that the their them then there these they this "
    "those through to up was we were what when where which who whoever why will "
    "with you your".split()
)


def content_tokens(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z]+", text.lower())
        if token not in STOPWORDS
    ]


def _load_indices(path: Path) -> list[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["indices"] if isinstance(payload, dict) else payload


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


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
    seed = 20260820
    selected = []
    rows = []
    candidate_counts = {}
    for genre, books in BOOK_STRATA.items():
        candidates = []
        for index in corpus.valid_indices:
            if (
                index in excluded
                or normalize_text(corpus.source_lines[index]) in excluded_sources
                or not 5 <= len(lexical_tokens(corpus.source_lines[index])) <= 30
                or corpus.verse_references[index].split()[0] not in books
                or not pev[index].strip()
                or pev[index].strip() == "<range>"
            ):
                continue
            source_count = len(content_tokens(corpus.source_lines[index]))
            pev_count = len(content_tokens(pev[index]))
            if not source_count:
                continue
            ratio = pev_count / source_count
            if 2.0 <= ratio < 3.0:
                candidates.append((index, source_count, pev_count, ratio))
        random.Random(stable_seed(seed, "gata-moderate-pev", genre)).shuffle(candidates)
        chosen = candidates[: ALLOCATION[genre]]
        if len(chosen) != ALLOCATION[genre]:
            raise ValueError(f"Could not select six gated rows for {genre}")
        candidate_counts[genre] = len(candidates)
        for index, source_count, pev_count, ratio in chosen:
            selected.append(index)
            rows.append(
                {
                    "target_index": index,
                    "genre": genre,
                    "reference": corpus.verse_references[index],
                    "source_words": len(lexical_tokens(corpus.source_lines[index])),
                    "source_content_words": source_count,
                    "pev_content_words": pev_count,
                    "pev_expansion_ratio": ratio,
                    "source_text": corpus.source_lines[index],
                }
            )
    data_dir = benchmark / "data"
    _write_json(data_dir / "evaluation_indices.json", selected)
    _write_json(
        data_dir / "selection_manifest.json",
        {
            "selection_status": "frozen before any moderate-PEV confirmation call",
            "selection_seed": seed,
            "policy": (
                "Deterministic random six-per-stratum Gata' sample after applying "
                "the outcome-discovered 2.0 <= PEV/source English content-word "
                "ratio < 3.0 gate; exclude approved and every prior or historical "
                "evaluation row and normalized source duplicate."
            ),
            "gate": {
                "token_regex": "[a-z]+ after lowercase",
                "stopwords": sorted(STOPWORDS),
                "minimum_inclusive": 2.0,
                "maximum_exclusive": 3.0,
            },
            "allocation": ALLOCATION,
            "eligible_candidate_counts": candidate_counts,
            "rows": rows,
        },
    )
    _write_json(
        data_dir / "provenance.json",
        {
            "selection_status": "frozen before any moderate-PEV confirmation call",
            "source_file": str(corpus.source_path),
            "source_sha256": file_sha256(corpus.source_path),
            "target_file": str(corpus.target_path),
            "target_availability_used": True,
            "gata_target_text_used_for_selection": False,
            "pev_content_used_for_selection": True,
            "pev_use_restricted_to_frozen_expansion_gate": True,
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
