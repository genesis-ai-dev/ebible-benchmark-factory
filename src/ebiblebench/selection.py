"""Reference-free selection among stochastic translation candidates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from sacrebleu.metrics import CHRF


@dataclass(frozen=True)
class MBRSelection:
    """One minimum-Bayes-risk selection and its peer-utility scores."""

    selected_index: int
    scores: tuple[float, ...]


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
