#!/usr/bin/env python3
"""Freeze fresh Gata' units gated by repeated matched differential evidence."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

from ebiblebench.alignment import lexical_tokens
from ebiblebench.contrastive import DEFAULT_BOUNDARY_STOPWORDS, MaskedContrastRetriever
from ebiblebench.corpus import CorpusPair, file_sha256, normalize_text
from ebiblebench.differential_lexicon import DifferentialLexicon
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
THRESHOLDS = {
    "maximum_positive_documents": 8,
    "minimum_source_documents": 4,
    "minimum_positive_documents": 3,
    "minimum_recall": 0.50,
    "maximum_control_rate": 0.25,
    "minimum_global_precision": 0.50,
    "minimum_matched_lift": 3.0,
    "maximum_background_fraction": 0.15,
    "minimum_query_positive_similarity": 0.08,
    "minimum_score": 0.90,
    "minimum_prefix_clusters": 3,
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


def _select_entries(lexicon, query, evidence, baseline_indices):
    candidates = []
    for row in evidence:
        induced = lexicon.induce_matched(
            query,
            row.focus,
            excluded_indices=baseline_indices,
            **THRESHOLDS,
        )
        if induced is not None:
            candidates.append(induced)
    candidates.sort(key=lambda item: (-item.score, item.focus))
    selected = []
    for candidate in candidates:
        if any(
            candidate.feature == prior.feature
            or f" {candidate.focus} " in f" {prior.focus} "
            or f" {prior.focus} " in f" {candidate.focus} "
            for prior in selected
        ):
            continue
        selected.append(candidate)
        if len(selected) == 2:
            break
    return selected, candidates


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
    approved_rows = [
        (index, corpus.source_lines[index], corpus.target_lines[index])
        for index in sorted(approved)
    ]
    miner = MaskedContrastRetriever(
        approved_rows,
        maximum_phrase_words=3,
        ignored_unigrams=IGNORED_UNIGRAMS,
        boundary_stopwords=DEFAULT_BOUNDARY_STOPWORDS,
    )
    lexicon = DifferentialLexicon(approved_rows)
    retriever = BranchingBM25(corpus, coverage_weight=0.5, max_restarts=10)
    seed = 20260809
    selected_indices = []
    selection_rows = []
    lexicon_rows = []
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
        random.Random(stable_seed(seed, "gata-differential-lexicon", genre)).shuffle(candidates)
        accepted = 0
        checked = 0
        for index in candidates:
            checked += 1
            source = corpus.source_lines[index]
            base = retriever.search_by_index(index, 20, allowed_indices=approved)
            baseline_indices = [row.index for row in base]
            evidence = miner.evidence(
                source,
                baseline_indices=set(baseline_indices),
                maximum_pairs=6,
                minimum_document_frequency=4,
                maximum_document_fraction=0.20,
                maximum_baseline_coverage=3,
                minimum_score=0.06,
            )
            entries, eligible = _select_entries(
                lexicon, source, evidence, baseline_indices
            )
            if not entries:
                continue
            selected_indices.append(index)
            selection_rows.append(
                {
                    "target_index": index,
                    "genre": genre,
                    "reference": corpus.verse_references[index],
                    "source_words": len(lexical_tokens(source)),
                    "source_text": source,
                    "source_focus_candidates": len(evidence),
                    "selected_lexicon_entries": len(entries),
                }
            )
            lexicon_rows.append(
                {
                    "target_index": index,
                    "unit_id": f"line-{index + 1:05d}",
                    "verse_reference": corpus.verse_references[index],
                    "source_text": source,
                    "baseline_indices": baseline_indices,
                    "entries": [asdict(item) for item in entries],
                    "all_eligible_entries": [asdict(item) for item in eligible],
                }
            )
            accepted += 1
            if accepted == 2:
                break
        if accepted != 2:
            raise ValueError(f"Could not select two eligible rows for {genre}")
        candidate_counts[genre] = checked

    data_dir = benchmark / "data"
    _write_json(data_dir / "evaluation_indices.json", selected_indices)
    _write_json(
        data_dir / "selection_manifest.json",
        {
            "selection_status": "frozen before any differential-lexicon translation call",
            "selection_seed": seed,
            "policy": (
                "Deterministic five-genre Gata' sample; exclude approved and every "
                "prior evaluation row and normalized source duplicate; require one "
                "or two entries under the frozen repeated WITH/matched-WITHOUT gate."
            ),
            "allocation": {genre: 2 for genre in BOOK_STRATA},
            "eligible_candidates_checked": candidate_counts,
            "rows": selection_rows,
        },
    )
    _write_json(
        data_dir / "lexicon_manifest.json",
        {
            "method": "query-masked repeated positive rows plus unique source-matched controls",
            "pair_and_focus_selection_uses_target_text": False,
            "target_association_uses_only_approved_translations": True,
            "evaluation_target_used": False,
            "thresholds": {**THRESHOLDS, "maximum_entries_per_unit": 2},
            "rows": lexicon_rows,
        },
    )
    _write_json(
        data_dir / "provenance.json",
        {
            "selection_status": "frozen before any differential-lexicon translation call",
            "source_file": str(corpus.source_path),
            "source_sha256": file_sha256(corpus.source_path),
            "target_file": str(corpus.target_path),
            "target_availability_used": True,
            "evaluation_target_text_used": False,
            "approved_target_text_used_for_association": True,
            "approved_file": str(approved_path.relative_to(project)),
            "approved_sha256": file_sha256(approved_path),
            "prior_evaluation_files": [
                {"path": str(path.relative_to(project)), "sha256": file_sha256(path)}
                for path in prior_files
            ],
            "approved_count": len(approved),
            "prior_evaluation_index_count": len(prior),
            "selected_count": len(selected_indices),
        },
    )
    print(
        json.dumps(
            {
                "selected": selected_indices,
                "eligible_candidates_checked": candidate_counts,
                "rows": selection_rows,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
