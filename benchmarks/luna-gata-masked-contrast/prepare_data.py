#!/usr/bin/env python3
"""Freeze fresh Gata' units selected by the source-only contrast gate."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from ebiblebench.alignment import lexical_tokens
from ebiblebench.contrastive import DEFAULT_BOUNDARY_STOPWORDS, MaskedContrastRetriever
from ebiblebench.corpus import CorpusPair, file_sha256, normalize_text
from ebiblebench.retrieval import BranchingBM25
from ebiblebench.sampling import stable_seed


BOOK_STRATA = {
    "gospels": {"MAT", "MRK", "LUK", "JHN"},
    "acts": {"ACT"},
    "pauline": {
        "ROM", "1CO", "2CO", "GAL", "EPH", "PHP", "COL", "1TH",
        "2TH", "1TI", "2TI", "TIT", "PHM",
    },
    "general_epistles": {"HEB", "JAS", "1PE", "2PE", "1JN", "2JN", "3JN", "JUD"},
    "revelation": {"REV"},
}
IGNORED_UNIGRAMS = frozenset(
    """
    a about above after again against all am an and any are as at be because
    been before being below between both but by can cannot could did do does
    doing down during each few for from further had has have having he her here
    hers herself him himself his how i if in into is it its itself just let may
    me more most must my myself no nor not of off on once only or other ought
    our ours ourselves out over own same she should so some still such than that
    the their theirs them themselves then there these they this those through to
    too under until up us very was we were what when where which while who whom
    whose why will with would you your yours yourself yourselves yet also
    """.split()
)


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
    approved_path = benchmark.parent / "luna-language-profile" / "data" / "approved_indices.json"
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

    rows = [
        (index, corpus.source_lines[index], corpus.target_lines[index])
        for index in sorted(approved)
    ]
    miner = MaskedContrastRetriever(
        rows,
        maximum_phrase_words=3,
        ignored_unigrams=IGNORED_UNIGRAMS,
        boundary_stopwords=DEFAULT_BOUNDARY_STOPWORDS,
    )
    retriever = BranchingBM25(corpus, coverage_weight=0.5, max_restarts=10)
    seed = 20260806
    selected: list[int] = []
    selection_rows = []
    evidence_rows = []
    candidate_counts = {}
    for genre, books in BOOK_STRATA.items():
        candidates = [
            index
            for index in corpus.valid_indices
            if index not in excluded
            and normalize_text(corpus.source_lines[index]) not in excluded_sources
            and 6 <= len(lexical_tokens(corpus.source_lines[index])) <= 35
            and corpus.verse_references[index].split()[0] in books
        ]
        random.Random(
            stable_seed(seed, "gata-masked-contrast", genre)
        ).shuffle(candidates)
        accepted = 0
        checked = 0
        for index in candidates:
            checked += 1
            base = retriever.search_by_index(index, 20, allowed_indices=approved)
            evidence = miner.evidence(
                corpus.source_lines[index],
                baseline_indices={row.index for row in base},
                maximum_pairs=3,
                minimum_document_frequency=2,
                maximum_document_fraction=0.20,
                maximum_baseline_coverage=2,
                minimum_score=0.09,
            )
            if len(evidence) != 3:
                continue
            selected.append(index)
            selection_rows.append(
                {
                    "target_index": index,
                    "genre": genre,
                    "reference": corpus.verse_references[index],
                    "source_words": len(lexical_tokens(corpus.source_lines[index])),
                    "source_text": corpus.source_lines[index],
                    "evidence_count": len(evidence),
                }
            )
            evidence_rows.append(
                {
                    "target_index": index,
                    "reference": corpus.verse_references[index],
                    "baseline_indices": [row.index for row in base],
                    "evidence": [
                        {
                            "focus": row.focus,
                            "positive_index": row.positive_index,
                            "negative_index": row.negative_index,
                            "baseline_coverage": row.baseline_coverage,
                            "source_document_frequency": row.source_document_frequency,
                            "query_positive_similarity": row.query_positive_similarity,
                            "positive_negative_similarity": row.positive_negative_similarity,
                            "score": row.score,
                        }
                        for row in evidence
                    ],
                }
            )
            accepted += 1
            if accepted == 2:
                break
        if accepted != 2:
            raise ValueError(f"Could not select two eligible rows for {genre}")
        candidate_counts[genre] = checked

    data_dir = benchmark / "data"
    _write_json(data_dir / "evaluation_indices.json", selected)
    _write_json(
        data_dir / "selection_manifest.json",
        {
            "selection_status": "frozen before any masked-contrast translation call",
            "selection_seed": seed,
            "policy": (
                "Source-only deterministic stratified sample from valid Gata' rows; "
                "exclude the 600 approved rows, every prior repository evaluation "
                "row and normalized source duplicate; require 6-35 English lexical "
                "tokens and exactly three evidence pairs under the frozen source-only gate."
            ),
            "allocation": {genre: 2 for genre in BOOK_STRATA},
            "eligible_candidates_checked": candidate_counts,
            "rows": selection_rows,
        },
    )
    _write_json(
        data_dir / "evidence_manifest.json",
        {
            "selection_uses_target_text": False,
            "method": "masked source phrase, closest positive context, closest source-only negative context",
            "rows": evidence_rows,
        },
    )
    _write_json(
        data_dir / "provenance.json",
        {
            "selection_status": "frozen before any masked-contrast translation call",
            "source_file": str(corpus.source_path),
            "source_sha256": file_sha256(corpus.source_path),
            "target_file": str(corpus.target_path),
            "target_availability_used": True,
            "target_text_used_for_selection": False,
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
    print(json.dumps({"selected": selected, "rows": selection_rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
