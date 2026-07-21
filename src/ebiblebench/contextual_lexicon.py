"""Masked-source contextual concordances for complete target-form evidence."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

from .alignment import LexicalHint, lexical_tokens


def _contains_sequence(tokens: Sequence[str], phrase: Sequence[str]) -> bool:
    width = len(phrase)
    return any(
        tuple(tokens[start : start + width]) == tuple(phrase)
        for start in range(0, len(tokens) - width + 1)
    )


def _without_phrase(tokens: Sequence[str], phrase: Sequence[str]) -> tuple[str, ...]:
    width = len(phrase)
    for start in range(0, len(tokens) - width + 1):
        if tuple(tokens[start : start + width]) == tuple(phrase):
            return tuple(tokens[:start]) + tuple(tokens[start + width :])
    return tuple(tokens)


@dataclass(frozen=True)
class ParallelEvidence:
    index: int
    focus: str
    source: str
    target: str
    attested_target_forms: tuple[str, ...]
    masked_context_similarity: float


class MaskedContextConcordancer:
    """Rank aligned evidence after removing the focal source expression.

    The focal expression is used only as an occurrence constraint. Similarity
    is calculated over what remains, reducing the chance that a polysemous
    exact word match dominates retrieval merely because its spelling matches.
    """

    def __init__(self, rows: Sequence[tuple[int, str, str]]):
        if len(rows) < 2:
            raise ValueError("A concordancer needs at least two parallel rows")
        self.rows = tuple(rows)
        self.source_tokens = {
            index: lexical_tokens(source) for index, source, _ in self.rows
        }
        document_frequency: Counter[str] = Counter()
        for tokens in self.source_tokens.values():
            document_frequency.update(set(tokens))
        count = len(self.rows)
        self.idf = {
            token: math.log((count + 1) / (frequency + 1)) + 1.0
            for token, frequency in document_frequency.items()
        }

    def _vector(self, tokens: Sequence[str]) -> dict[str, float]:
        frequencies = Counter(tokens)
        return {
            token: frequency * self.idf.get(token, math.log(len(self.rows) + 1))
            for token, frequency in frequencies.items()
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
        hints: Iterable[LexicalHint],
        *,
        max_focuses: int = 4,
        max_forms: int = 2,
        minimum_similarity: float = 0.0,
    ) -> tuple[ParallelEvidence, ...]:
        query_tokens = lexical_tokens(query)
        # ``hints`` arrives in the aligner's confidence order. Preserve that
        # order across different focus expressions: cosine scores for two
        # unrelated masked queries are not calibrated against one another.
        # Masked similarity ranks occurrences *within* a focus only.
        selected: list[ParallelEvidence] = []
        for hint in hints:
            phrase = lexical_tokens(hint.source)
            if not phrase or not _contains_sequence(query_tokens, phrase):
                continue
            masked_query = self._vector(_without_phrase(query_tokens, phrase))
            candidates: list[ParallelEvidence] = []
            for index, source, target in self.rows:
                source_tokens = self.source_tokens[index]
                if not _contains_sequence(source_tokens, phrase):
                    continue
                target_tokens = lexical_tokens(target)
                forms = tuple(
                    dict.fromkeys(
                        token
                        for token in target_tokens
                        if any(
                            stem in token or token in stem
                            for stem in hint.targets
                        )
                    )
                )[:max_forms]
                if not forms:
                    continue
                similarity = self._cosine(
                    masked_query,
                    self._vector(_without_phrase(source_tokens, phrase)),
                )
                candidates.append(
                    ParallelEvidence(
                        index=index,
                        focus=hint.source,
                        source=source.strip(),
                        target=target.strip(),
                        attested_target_forms=forms,
                        masked_context_similarity=similarity,
                    )
                )
            if candidates:
                candidates.sort(
                    key=lambda row: (-row.masked_context_similarity, row.index)
                )
                if candidates[0].masked_context_similarity >= minimum_similarity:
                    selected.append(candidates[0])
        return tuple(selected[:max_focuses])
