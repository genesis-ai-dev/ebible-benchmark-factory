"""Reference-free selection among stochastic translation candidates."""

from __future__ import annotations

import math
import unicodedata
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Sequence

from sacrebleu.metrics import CHRF


@dataclass(frozen=True)
class MBRSelection:
    """One minimum-Bayes-risk selection and its peer-utility scores."""

    selected_index: int
    scores: tuple[float, ...]


@dataclass(frozen=True)
class CharNgramSelection:
    """One target-language-model selection and its mean log scores."""

    selected_index: int
    scores: tuple[float, ...]


class CharNgramLanguageModel:
    """Small target-only character n-gram model with additive smoothing.

    The model is deliberately language-agnostic: it normalizes Unicode to NFC,
    case-folds, collapses whitespace, and otherwise treats every code point as
    a symbol. Scores are mean log probabilities so candidate length alone does
    not determine the choice.
    """

    _START = "<start>"
    _END = "<end>"

    def __init__(
        self,
        counts: Counter[tuple[str, ...]],
        context_counts: Counter[tuple[str, ...]],
        vocabulary_size: int,
        *,
        order: int,
        alpha: float,
    ):
        self.counts = counts
        self.context_counts = context_counts
        self.vocabulary_size = vocabulary_size
        self.order = order
        self.alpha = alpha

    @staticmethod
    def _symbols(text: str) -> tuple[str, ...]:
        normalized = unicodedata.normalize("NFC", " ".join(text.casefold().split()))
        return tuple(normalized)

    @classmethod
    def fit(
        cls,
        texts: Iterable[str],
        *,
        order: int = 5,
        alpha: float = 0.1,
    ) -> "CharNgramLanguageModel":
        if order < 2:
            raise ValueError("character n-gram order must be at least two")
        if alpha <= 0:
            raise ValueError("character n-gram alpha must be positive")
        counts: Counter[tuple[str, ...]] = Counter()
        context_counts: Counter[tuple[str, ...]] = Counter()
        vocabulary: set[str] = {cls._END}
        training_rows = 0
        for text in texts:
            symbols = cls._symbols(text)
            if not symbols:
                continue
            training_rows += 1
            vocabulary.update(symbols)
            sequence = (cls._START,) * (order - 1) + symbols + (cls._END,)
            for end in range(order - 1, len(sequence)):
                ngram = sequence[end - order + 1 : end + 1]
                counts[ngram] += 1
                context_counts[ngram[:-1]] += 1
        if not training_rows:
            raise ValueError("character language model needs non-empty training text")
        return cls(
            counts,
            context_counts,
            len(vocabulary),
            order=order,
            alpha=alpha,
        )

    def score(self, text: str) -> float:
        """Return length-normalized smoothed log probability; higher is better."""

        symbols = self._symbols(text)
        if not symbols:
            raise ValueError("character language model cannot score empty text")
        sequence = (self._START,) * (self.order - 1) + symbols + (self._END,)
        values = []
        for end in range(self.order - 1, len(sequence)):
            ngram = sequence[end - self.order + 1 : end + 1]
            numerator = self.counts[ngram] + self.alpha
            denominator = (
                self.context_counts[ngram[:-1]]
                + self.alpha * self.vocabulary_size
            )
            values.append(math.log(numerator / denominator))
        return sum(values) / len(values)

    def select(self, hypotheses: Sequence[str]) -> CharNgramSelection:
        if len(hypotheses) < 2:
            raise ValueError("character language-model selection needs at least two hypotheses")
        scores = tuple(self.score(hypothesis) for hypothesis in hypotheses)
        selected = max(range(len(scores)), key=lambda index: (scores[index], -index))
        return CharNgramSelection(selected_index=selected, scores=scores)


def chrf_mbr_select(hypotheses: Sequence[str]) -> MBRSelection:
    """Select the candidate with greatest mean chrF++ utility to its peers.

    Every other sampled candidate is treated as a pseudo-reference. Standard
    chrF++ uses recall-weighted F2, so the utility rewards a candidate that
    preserves character and word n-gram evidence recurring across the sample.
    Gold references, source text, and language-specific resources are absent.
    Ties resolve to the earliest candidate for deterministic behavior.
    """

    if len(hypotheses) < 2:
        raise ValueError("chrF-MBR requires at least two hypotheses")
    if any(not hypothesis.strip() for hypothesis in hypotheses):
        raise ValueError("chrF-MBR hypotheses must be non-empty")
    metric = CHRF(word_order=2)
    scores = tuple(
        sum(
            metric.sentence_score(candidate, [peer]).score
            for peer_index, peer in enumerate(hypotheses)
            if peer_index != candidate_index
        )
        / (len(hypotheses) - 1)
        for candidate_index, candidate in enumerate(hypotheses)
    )
    selected = max(range(len(scores)), key=lambda index: (scores[index], -index))
    return MBRSelection(selected_index=selected, scores=scores)


def expected_best_of_n(scores: Sequence[float], n: int) -> float:
    """Mean of the maximum over every n-subset of a finite candidate pool.

    This is the oracle Best-of-N estimand when a picker may use gold quality:
    the expected score if N exchangeable draws are generated and the best is
    kept. n=1 is the mean; n=len(scores) is the pool maximum.
    """

    pool = len(scores)
    if n < 1:
        raise ValueError("best-of-n size must be at least one")
    if n > pool:
        raise ValueError("best-of-n size cannot exceed the candidate pool")
    if pool == 0:
        raise ValueError("best-of-n needs at least one score")
    total = sum(max(subset) for subset in combinations(scores, n))
    return total / math.comb(pool, n)
