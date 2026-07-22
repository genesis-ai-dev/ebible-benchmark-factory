#!/usr/bin/env python3
"""Search the visible parallel corpus with the factory's branching BM25."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "lib"))

from ebiblebench.corpus import CorpusPair
from ebiblebench.retrieval import BranchingBM25


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--line-number", type=int, required=True)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    if args.top_k < 1 or args.top_k > 50:
        raise ValueError("top-k must be between 1 and 50")
    corpus = CorpusPair.load(
        PROJECT / "corpus" / "source.txt",
        PROJECT / "corpus" / "target.masked.txt",
        PROJECT / "corpus" / "vref.txt",
    )
    index = args.line_number - 1
    results = BranchingBM25(
        corpus,
        coverage_weight=0.5,
        max_restarts=10,
    ).search_by_index(index, args.top_k)
    payload = [
        {
            "line_number": row.line_number,
            "verse_reference": corpus.verse_references[row.index],
            "source": row.source,
            "translation": row.target,
            "score": row.score,
            "coverage": row.coverage,
            "branch_query": row.branch_query,
            "covered_substring": row.covered_substring,
        }
        for row in results
    ]
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
