"""Deterministic retrieval strategies for selecting translation examples."""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

from .corpus import CorpusPair, normalize_text


@dataclass(frozen=True)
class SearchResult:
    index: int
    line_number: int
    source: str
    target: str
    score: float
    coverage: float
    branch_query: str = ""
    covered_substring: str = ""


class BM25Index:
    def __init__(self, corpus: CorpusPair, k1: float = 1.5, b: float = 0.75):
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.doc_lengths: dict[int, int] = {}
        self.term_frequencies: dict[int, Counter[str]] = {}
        self.doc_token_sets: dict[int, set[str]] = {}
        self.document_frequencies: Counter[str] = Counter()
        for index in corpus.valid_indices:
            tokens = normalize_text(corpus.source_lines[index]).split()
            token_set = set(tokens)
            self.doc_lengths[index] = len(tokens)
            self.term_frequencies[index] = Counter(tokens)
            self.doc_token_sets[index] = token_set
            self.document_frequencies.update(token_set)
        self.document_count = len(self.doc_lengths)
        self.average_length = sum(self.doc_lengths.values()) / self.document_count

    def score(self, query_tokens: Sequence[str], index: int) -> float:
        total = 0.0
        frequencies = self.term_frequencies[index]
        length = self.doc_lengths[index]
        for token in query_tokens:
            frequency = frequencies.get(token, 0)
            if not frequency:
                continue
            document_frequency = self.document_frequencies[token]
            inverse_frequency = math.log(
                (self.document_count - document_frequency + 0.5)
                / (document_frequency + 0.5)
                + 1
            )
            denominator = frequency + self.k1 * (
                1 - self.b + self.b * (length / self.average_length)
            )
            total += inverse_frequency * (frequency * (self.k1 + 1) / denominator)
        return total


def _token_coverage(query_tokens: set[str], document_tokens: set[str]) -> float:
    return (
        len(query_tokens.intersection(document_tokens)) / len(query_tokens)
        if query_tokens
        else 0.0
    )


def _coverage(query: str, document: str) -> float:
    return _token_coverage(
        set(normalize_text(query).split()),
        set(normalize_text(document).split()),
    )


def _longest_covered_substring(query: str, document: str) -> str:
    query_tokens = normalize_text(query).split()
    document_tokens = set(normalize_text(document).split())
    best: list[str] = []
    for start in range(len(query_tokens)):
        for end in range(start + 1, len(query_tokens) + 1):
            candidate = query_tokens[start:end]
            if len(candidate) > len(best) and all(token in document_tokens for token in candidate):
                best = candidate
    return " ".join(best)


class BM25Retriever:
    """Rank by full-query BM25 with deterministic index tie-breaking."""

    name = "bm25"

    def __init__(self, corpus: CorpusPair):
        self.corpus = corpus
        self.index = BM25Index(corpus)

    def search(
        self,
        query: str,
        top_k: int,
        *,
        allowed_indices: Iterable[int] | None = None,
        exclude_indices: Iterable[int] = (),
    ) -> list[SearchResult]:
        allowed = set(allowed_indices) if allowed_indices is not None else set(self.corpus.valid_indices)
        allowed.intersection_update(self.corpus.valid_index_set)
        allowed.difference_update(exclude_indices)
        tokens = normalize_text(query).split()
        ranked = sorted(
            ((self.index.score(tokens, index), index) for index in allowed),
            key=lambda item: (-item[0], item[1]),
        )[:top_k]
        return [
            SearchResult(
                index=index,
                line_number=index + 1,
                source=self.corpus.source_lines[index].strip(),
                target=self.corpus.target_lines[index].strip(),
                score=score,
                coverage=_coverage(query, self.corpus.source_lines[index]),
            )
            for score, index in ranked
        ]

    def search_by_index(
        self,
        index: int,
        top_k: int,
        *,
        allowed_indices: Iterable[int] | None = None,
    ) -> list[SearchResult]:
        return self.search(
            self.corpus.source_lines[index],
            top_k,
            allowed_indices=allowed_indices,
            exclude_indices={index},
        )


class BranchingBM25(BM25Retriever):
    """Retrieve diverse examples by repeatedly splitting covered query spans."""

    name = "branching-bm25"

    def __init__(
        self,
        corpus: CorpusPair,
        coverage_weight: float = 0.5,
        max_restarts: int = 3,
    ):
        super().__init__(corpus)
        self.coverage_weight = coverage_weight
        self.max_restarts = max_restarts

    def search(
        self,
        query: str,
        top_k: int,
        *,
        allowed_indices: Iterable[int] | None = None,
        exclude_indices: Iterable[int] = (),
    ) -> list[SearchResult]:
        allowed = set(allowed_indices) if allowed_indices is not None else set(self.corpus.valid_indices)
        allowed.intersection_update(self.corpus.valid_index_set)
        used = set(exclude_indices)
        candidates = sorted(allowed.difference(used))
        original = normalize_text(query)
        branches = [original]
        results: list[SearchResult] = []
        restarts = 0
        while len(results) < top_k and restarts < self.max_restarts:
            if not branches:
                restarts += 1
                branches = [original]
                continue
            best: tuple[float, int, int] | None = None
            for branch_number, branch in enumerate(branches):
                tokens = branch.split()
                branch_tokens = set(tokens)
                for index in candidates:
                    if index in used:
                        continue
                    coverage = _token_coverage(
                        branch_tokens, self.index.doc_token_sets[index]
                    )
                    score = self.index.score(tokens, index) * (
                        1 + self.coverage_weight * coverage
                    )
                    candidate = (score, -index, -branch_number)
                    if best is None or candidate > best:
                        best = candidate
            if best is None:
                break
            score, negative_index, negative_branch = best
            index = -negative_index
            branch_number = -negative_branch
            branch = branches.pop(branch_number)
            source = self.corpus.source_lines[index].strip()
            covered = _longest_covered_substring(branch, source)
            results.append(
                SearchResult(
                    index=index,
                    line_number=index + 1,
                    source=source,
                    target=self.corpus.target_lines[index].strip(),
                    score=score,
                    coverage=_token_coverage(
                        set(original.split()), self.index.doc_token_sets[index]
                    ),
                    branch_query=branch,
                    covered_substring=covered,
                )
            )
            used.add(index)
            if covered:
                remainder = branch.replace(covered, " | ")
                branches.extend(
                    part.strip() for part in remainder.split("|") if part.strip()
                )
        return results


class RandomRetriever(BM25Retriever):
    """Deterministic negative-control retriever."""

    name = "random"

    def __init__(self, corpus: CorpusPair, seed: int = 0):
        super().__init__(corpus)
        self.seed = seed

    def search(
        self,
        query: str,
        top_k: int,
        *,
        allowed_indices: Iterable[int] | None = None,
        exclude_indices: Iterable[int] = (),
    ) -> list[SearchResult]:
        allowed = set(allowed_indices) if allowed_indices is not None else set(self.corpus.valid_indices)
        allowed.intersection_update(self.corpus.valid_index_set)
        allowed.difference_update(exclude_indices)
        digest = hashlib.sha256(f"{self.seed}|{query}".encode("utf-8")).hexdigest()
        rng = random.Random(int(digest[:16], 16))
        chosen = rng.sample(sorted(allowed), min(top_k, len(allowed)))
        return [
            SearchResult(
                index=index,
                line_number=index + 1,
                source=self.corpus.source_lines[index].strip(),
                target=self.corpus.target_lines[index].strip(),
                score=0.0,
                coverage=_coverage(query, self.corpus.source_lines[index]),
            )
            for index in chosen
        ]
