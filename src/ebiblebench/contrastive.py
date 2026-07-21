"""Source-only masked contrast retrieval over approved parallel examples.

The retriever selects evidence using source text alone.  Target text is carried
through only after the positive and negative rows have been chosen, which makes
the method usable with any script and prevents target-reference information
from influencing the retrieval score.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Collection, Sequence

from .alignment import lexical_tokens


DEFAULT_BOUNDARY_STOPWORDS = frozenset(
    """
    a an and are as at be because been being but by did do does for from had has have
    he her hers him his i if in into is it its let may me my no nor not of on one
    or our ours she should so than that the their theirs them then there these
    they this those through to until us was we were what when where which while who
    whom whose why will with you your yours
    """.split()
)


@dataclass(frozen=True)
class ContrastiveEvidence:
    """A source-selected positive/negative pair for one query focus."""

    focus: str
    positive_index: int
    positive_source: str
    positive_target: str
    negative_index: int
    negative_source: str
    negative_target: str
    baseline_coverage: int
    source_document_frequency: int
    query_positive_similarity: float
    positive_negative_similarity: float
    score: float


def _contains(tokens: Sequence[str], phrase: Sequence[str]) -> bool:
    width = len(phrase)
    return any(
        tuple(tokens[start : start + width]) == tuple(phrase)
        for start in range(0, len(tokens) - width + 1)
    )


def _without(tokens: Sequence[str], phrase: Sequence[str]) -> tuple[str, ...]:
    """Remove the first exact phrase occurrence from a token sequence."""

    width = len(phrase)
    for start in range(0, len(tokens) - width + 1):
        if tuple(tokens[start : start + width]) == tuple(phrase):
            return tuple(tokens[:start]) + tuple(tokens[start + width :])
    return tuple(tokens)


def _phrase_inventory(
    tokens: Sequence[str],
    *,
    maximum_words: int,
    ignored_unigrams: Collection[str],
    boundary_stopwords: Collection[str],
) -> set[tuple[str, ...]]:
    ignored = {token.casefold() for token in ignored_unigrams}
    blocked = {token.casefold() for token in boundary_stopwords}
    phrases: set[tuple[str, ...]] = set()
    for width in range(1, maximum_words + 1):
        for start in range(0, len(tokens) - width + 1):
            phrase = tuple(tokens[start : start + width])
            if width == 1:
                if phrase[0] not in ignored:
                    phrases.add(phrase)
                continue
            if phrase[0] in blocked or phrase[-1] in blocked:
                continue
            if any(token not in ignored for token in phrase):
                phrases.add(phrase)
    return phrases


class MaskedContrastRetriever:
    """Retrieve matched source contrasts without inspecting target text.

    For each eligible query phrase, the retriever removes that phrase and
    finds an approved positive row whose remaining source context is closest.
    It then finds a nearby approved row that lacks the focus.  The pair is
    useful because the full validated translations let a model reason about
    target-side differences without trusting an automatically extracted word.
    """

    def __init__(
        self,
        rows: Sequence[tuple[int, str, str]],
        *,
        maximum_phrase_words: int = 3,
        ignored_unigrams: Collection[str] = (),
        boundary_stopwords: Collection[str] = DEFAULT_BOUNDARY_STOPWORDS,
    ):
        if len(rows) < 3:
            raise ValueError("Masked contrast retrieval needs at least three rows")
        if maximum_phrase_words < 1:
            raise ValueError("maximum_phrase_words must be positive")
        self.rows = tuple(rows)
        self.maximum_phrase_words = maximum_phrase_words
        self.ignored_unigrams = frozenset(
            token.casefold() for token in ignored_unigrams
        )
        self.boundary_stopwords = frozenset(
            token.casefold() for token in boundary_stopwords
        )
        self.tokens = {
            index: lexical_tokens(source) for index, source, _ in self.rows
        }
        self.phrases = {
            index: _phrase_inventory(
                self.tokens[index],
                maximum_words=maximum_phrase_words,
                ignored_unigrams=self.ignored_unigrams,
                boundary_stopwords=self.boundary_stopwords,
            )
            for index, _, _ in self.rows
        }
        self.rows_by_index = {index: (source, target) for index, source, target in rows}
        if len(self.rows_by_index) != len(self.rows):
            raise ValueError("Parallel evidence indices must be unique")
        self.phrase_document_frequency: Counter[tuple[str, ...]] = Counter()
        source_document_frequency: Counter[str] = Counter()
        for index in self.rows_by_index:
            self.phrase_document_frequency.update(self.phrases[index])
            source_document_frequency.update(set(self.tokens[index]))
        count = len(self.rows)
        self.idf = {
            token: math.log((count + 1) / (frequency + 1)) + 1.0
            for token, frequency in source_document_frequency.items()
        }
        self.default_idf = math.log(count + 1) + 1.0

    def _vector(self, tokens: Sequence[str]) -> dict[str, float]:
        counts = Counter(tokens)
        return {
            token: frequency * self.idf.get(token, self.default_idf)
            for token, frequency in counts.items()
        }

    @staticmethod
    def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
        shared = set(left).intersection(right)
        numerator = sum(left[token] * right[token] for token in shared)
        left_norm = math.sqrt(sum(value * value for value in left.values()))
        right_norm = math.sqrt(sum(value * value for value in right.values()))
        if not left_norm or not right_norm:
            return 0.0
        return numerator / (left_norm * right_norm)

    def evidence(
        self,
        query: str,
        *,
        baseline_indices: Collection[int] = (),
        maximum_pairs: int = 4,
        minimum_document_frequency: int = 2,
        maximum_document_fraction: float = 0.20,
        maximum_baseline_coverage: int = 2,
        minimum_score: float = 0.09,
    ) -> tuple[ContrastiveEvidence, ...]:
        if maximum_pairs < 1:
            return ()
        if minimum_document_frequency < 1:
            raise ValueError("minimum_document_frequency must be positive")
        if not 0.0 < maximum_document_fraction <= 1.0:
            raise ValueError("maximum_document_fraction must be in (0, 1]")
        baseline = set(baseline_indices)
        unknown = baseline.difference(self.rows_by_index)
        if unknown:
            raise ValueError(f"Unknown baseline evidence indices: {sorted(unknown)[:3]}")

        query_tokens = lexical_tokens(query)
        query_phrases = _phrase_inventory(
            query_tokens,
            maximum_words=self.maximum_phrase_words,
            ignored_unigrams=self.ignored_unigrams,
            boundary_stopwords=self.boundary_stopwords,
        )
        baseline_coverage = Counter(
            phrase
            for index in baseline
            for phrase in self.phrases[index]
        )
        row_count = len(self.rows)
        candidates: list[tuple[float, tuple[str, ...], dict]] = []
        for phrase in query_phrases:
            document_frequency = self.phrase_document_frequency[phrase]
            coverage = baseline_coverage[phrase]
            if (
                document_frequency < minimum_document_frequency
                or document_frequency / row_count > maximum_document_fraction
                or coverage > maximum_baseline_coverage
            ):
                continue
            masked_query = self._vector(_without(query_tokens, phrase))
            positives: list[tuple[float, int]] = []
            for index in self.rows_by_index:
                if index in baseline or phrase not in self.phrases[index]:
                    continue
                similarity = self._cosine(
                    masked_query,
                    self._vector(_without(self.tokens[index], phrase)),
                )
                positives.append((similarity, index))
            if not positives:
                continue
            positive_similarity, positive_index = max(
                positives, key=lambda item: (item[0], -item[1])
            )
            masked_positive = self._vector(
                _without(self.tokens[positive_index], phrase)
            )
            negatives: list[tuple[float, int]] = []
            for index in self.rows_by_index:
                if (
                    index in baseline
                    or index == positive_index
                    or phrase in self.phrases[index]
                ):
                    continue
                candidate = self._vector(self.tokens[index])
                similarity = (
                    self._cosine(masked_query, candidate)
                    + self._cosine(masked_positive, candidate)
                ) / 2.0
                negatives.append((similarity, index))
            if not negatives:
                continue
            negative_similarity, negative_index = max(
                negatives, key=lambda item: (item[0], -item[1])
            )
            mean_information = sum(
                self.idf.get(token, self.default_idf) for token in phrase
            ) / len(phrase)
            specificity = 1.0 + 0.65 * (len(phrase) - 1)
            score = (
                mean_information
                * specificity
                * (0.10 + positive_similarity)
                * (0.10 + negative_similarity)
                / (1 + coverage)
            )
            if score < minimum_score:
                continue
            candidates.append(
                (
                    score,
                    phrase,
                    {
                        "positive_index": positive_index,
                        "negative_index": negative_index,
                        "coverage": coverage,
                        "document_frequency": document_frequency,
                        "positive_similarity": positive_similarity,
                        "negative_similarity": negative_similarity,
                    },
                )
            )

        candidates.sort(
            key=lambda item: (-item[0], -len(item[1]), " ".join(item[1]))
        )
        selected: list[ContrastiveEvidence] = []
        used_indices: set[int] = set()
        used_phrases: list[tuple[str, ...]] = []
        for score, phrase, details in candidates:
            positive_index = int(details["positive_index"])
            negative_index = int(details["negative_index"])
            if positive_index in used_indices or negative_index in used_indices:
                continue
            phrase_text = " ".join(phrase)
            if any(
                f" {phrase_text} " in f" {' '.join(existing)} "
                or f" {' '.join(existing)} " in f" {phrase_text} "
                for existing in used_phrases
            ):
                continue
            positive_source, positive_target = self.rows_by_index[positive_index]
            negative_source, negative_target = self.rows_by_index[negative_index]
            selected.append(
                ContrastiveEvidence(
                    focus=phrase_text,
                    positive_index=positive_index,
                    positive_source=positive_source,
                    positive_target=positive_target,
                    negative_index=negative_index,
                    negative_source=negative_source,
                    negative_target=negative_target,
                    baseline_coverage=int(details["coverage"]),
                    source_document_frequency=int(details["document_frequency"]),
                    query_positive_similarity=float(details["positive_similarity"]),
                    positive_negative_similarity=float(details["negative_similarity"]),
                    score=score,
                )
            )
            used_indices.update((positive_index, negative_index))
            used_phrases.append(phrase)
            if len(selected) == maximum_pairs:
                break
        return tuple(selected)
