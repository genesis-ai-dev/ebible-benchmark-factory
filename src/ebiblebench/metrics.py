"""Translation metrics used by the benchmark runner."""

from __future__ import annotations

import re
from typing import Sequence

from sacrebleu.metrics import BLEU, CHRF, TER


def target_tokens(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text.casefold(), flags=re.UNICODE)


def edit_distance(left: Sequence[str], right: Sequence[str]) -> int:
    if len(left) > len(right):
        left, right = right, left
    previous = list(range(len(left) + 1))
    for row_number, right_token in enumerate(right, 1):
        current = [row_number]
        for column_number, left_token in enumerate(left, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column_number] + 1,
                    previous[column_number - 1] + (left_token != right_token),
                )
            )
        previous = current
    return previous[-1]


def word_edits(hypothesis: str, reference: str) -> int:
    return edit_distance(target_tokens(hypothesis), target_tokens(reference))


class TranslationScorer:
    def __init__(self):
        self.bleu = BLEU(effective_order=True)
        self.chrf = CHRF(word_order=2)
        self.ter = TER()

    def sentence(self, hypothesis: str, reference: str) -> dict[str, float]:
        if not hypothesis:
            edits = len(target_tokens(reference))
            return {
                "chrf": 0.0,
                "bleu": 0.0,
                "ter": 200.0,
                "word_edits": float(edits),
                "capped_word_edits": float(edits),
            }
        edits = word_edits(hypothesis, reference)
        return {
            "chrf": self.chrf.sentence_score(hypothesis, [reference]).score,
            "bleu": self.bleu.sentence_score(hypothesis, [reference]).score,
            "ter": min(200.0, self.ter.sentence_score(hypothesis, [reference]).score),
            "word_edits": float(edits),
            "capped_word_edits": float(min(edits, len(target_tokens(reference)))),
        }

    def corpus(
        self, hypotheses: Sequence[str], references: Sequence[str]
    ) -> dict[str, float]:
        return {
            "chrf": self.chrf.corpus_score(hypotheses, [references]).score,
            "bleu": self.bleu.corpus_score(hypotheses, [references]).score,
            "ter": self.ter.corpus_score(hypotheses, [references]).score,
        }
