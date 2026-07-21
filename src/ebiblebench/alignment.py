"""Small, dependency-free lexical alignment helpers for parallel corpora.

The implementation is deliberately modest: IBM Model 1 learns token
translation probabilities from verse-aligned text, then retains only
bidirectionally supported query-token hints.  It uses no target-language
dictionary, morphology, or pretrained multilingual model.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Collection, Iterable, Sequence


TOKEN_RE = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*", re.UNICODE)


def lexical_tokens(text: str) -> tuple[str, ...]:
    """Return lowercase Unicode lexical tokens while preserving compounds."""

    return tuple(match.group(0).casefold() for match in TOKEN_RE.finditer(text))


@dataclass(frozen=True)
class LexicalHint:
    source: str
    targets: tuple[str, ...]
    confidence: float
    source_sentence_count: int


class _DirectionalIBM1:
    def __init__(self, probabilities: dict[str, dict[str, float]]):
        self.probabilities = probabilities

    @classmethod
    def fit(
        cls,
        pairs: Sequence[tuple[Sequence[str], Sequence[str]]],
        *,
        iterations: int,
        include_null: bool,
    ) -> "_DirectionalIBM1":
        cooccurrences: dict[str, set[str]] = defaultdict(set)
        prepared: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        for source_tokens, target_tokens in pairs:
            source = tuple(dict.fromkeys(source_tokens))
            target = tuple(dict.fromkeys(target_tokens))
            if not source or not target:
                continue
            if include_null:
                source = ("<null>", *source)
            prepared.append((source, target))
            for source_token in source:
                cooccurrences[source_token].update(target)

        probabilities = {
            source_token: {
                target_token: 1.0 / len(target_tokens)
                for target_token in target_tokens
            }
            for source_token, target_tokens in cooccurrences.items()
            if target_tokens
        }
        for _ in range(iterations):
            counts: dict[str, dict[str, float]] = defaultdict(
                lambda: defaultdict(float)
            )
            totals: dict[str, float] = defaultdict(float)
            for source, target in prepared:
                for target_token in target:
                    normalizer = sum(
                        probabilities[source_token].get(target_token, 0.0)
                        for source_token in source
                    )
                    if normalizer <= 0.0:
                        continue
                    for source_token in source:
                        contribution = (
                            probabilities[source_token].get(target_token, 0.0)
                            / normalizer
                        )
                        if contribution:
                            counts[source_token][target_token] += contribution
                            totals[source_token] += contribution
            probabilities = {
                source_token: {
                    target_token: value / totals[source_token]
                    for target_token, value in target_counts.items()
                }
                for source_token, target_counts in counts.items()
                if totals[source_token] > 0.0
            }
        return cls(probabilities)


class IBM1LexicalAligner:
    """Bidirectional IBM Model 1 with conservative mutual hint extraction."""

    def __init__(
        self,
        forward: _DirectionalIBM1,
        reverse: _DirectionalIBM1,
        source_sentence_counts: Counter[str],
        target_sentence_counts: Counter[str],
        sentence_count: int,
    ):
        self.forward = forward
        self.reverse = reverse
        self.source_sentence_counts = source_sentence_counts
        self.target_sentence_counts = target_sentence_counts
        self.sentence_count = sentence_count

    @classmethod
    def fit(
        cls,
        bitext: Iterable[tuple[str, str]],
        *,
        iterations: int = 8,
    ) -> "IBM1LexicalAligner":
        if iterations < 1:
            raise ValueError("iterations must be positive")
        token_pairs: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        source_counts: Counter[str] = Counter()
        target_counts: Counter[str] = Counter()
        for source_text, target_text in bitext:
            source = lexical_tokens(source_text)
            target = lexical_tokens(target_text)
            if not source or not target:
                continue
            token_pairs.append((source, target))
            source_counts.update(set(source))
            target_counts.update(set(target))
        if len(token_pairs) < 2:
            raise ValueError("IBM Model 1 needs at least two non-empty sentence pairs")
        forward = _DirectionalIBM1.fit(
            token_pairs, iterations=iterations, include_null=True
        )
        reverse_pairs = [(target, source) for source, target in token_pairs]
        reverse = _DirectionalIBM1.fit(
            reverse_pairs, iterations=iterations, include_null=True
        )
        return cls(
            forward,
            reverse,
            source_counts,
            target_counts,
            len(token_pairs),
        )

    def hints(
        self,
        query: str,
        *,
        max_source_terms: int = 12,
        max_targets_per_term: int = 2,
        minimum_source_sentences: int = 2,
        minimum_target_sentences: int = 2,
        minimum_forward_probability: float = 0.04,
        minimum_reverse_probability: float = 0.04,
        minimum_confidence: float = 0.08,
        maximum_source_document_fraction: float = 0.35,
        reverse_rank: int = 3,
        ignored_source_tokens: Collection[str] = (),
    ) -> tuple[LexicalHint, ...]:
        """Extract high-confidence, bidirectionally supported query hints.

        Confidence is the geometric mean of the two IBM-1 directions. Very
        common source tokens are filtered statistically rather than through a
        hand-written language-specific stop list.
        """

        if max_source_terms < 1 or max_targets_per_term < 1:
            return ()
        ignored = {token.casefold() for token in ignored_source_tokens}
        query_tokens = tuple(
            token
            for token in dict.fromkeys(lexical_tokens(query))
            if token not in ignored
        )
        hints: list[LexicalHint] = []
        for source_token in query_tokens:
            source_count = self.source_sentence_counts[source_token]
            if source_count < minimum_source_sentences:
                continue
            if source_count / self.sentence_count > maximum_source_document_fraction:
                continue
            candidates = sorted(
                self.forward.probabilities.get(source_token, {}).items(),
                key=lambda item: (-item[1], item[0]),
            )
            accepted: list[tuple[str, float]] = []
            for target_token, forward_probability in candidates:
                if forward_probability < minimum_forward_probability:
                    break
                if target_token == "<null>":
                    continue
                if self.target_sentence_counts[target_token] < minimum_target_sentences:
                    continue
                reverse_candidates = sorted(
                    self.reverse.probabilities.get(target_token, {}).items(),
                    key=lambda item: (-item[1], item[0]),
                )
                reverse_lookup = dict(reverse_candidates)
                reverse_probability = reverse_lookup.get(source_token, 0.0)
                reverse_top = {
                    token
                    for token, _ in reverse_candidates[:reverse_rank]
                    if token != "<null>"
                }
                if (
                    reverse_probability < minimum_reverse_probability
                    or source_token not in reverse_top
                ):
                    continue
                confidence = math.sqrt(
                    forward_probability * reverse_probability
                )
                if confidence < minimum_confidence:
                    continue
                accepted.append((target_token, confidence))
                if len(accepted) == max_targets_per_term:
                    break
            if accepted:
                hints.append(
                    LexicalHint(
                        source=source_token,
                        targets=tuple(target for target, _ in accepted),
                        confidence=max(confidence for _, confidence in accepted),
                        source_sentence_count=source_count,
                    )
                )
        hints.sort(key=lambda hint: (-hint.confidence, hint.source))
        return tuple(hints[:max_source_terms])


def _source_ngrams(
    text: str,
    *,
    maximum_words: int,
    ignored_tokens: Collection[str],
    blocked_boundary_tokens: Collection[str] = (),
) -> set[str]:
    tokens = lexical_tokens(text)
    ignored = {token.casefold() for token in ignored_tokens}
    blocked = {token.casefold() for token in blocked_boundary_tokens}
    return {
        " ".join(tokens[start : start + width])
        for width in range(1, maximum_words + 1)
        for start in range(0, len(tokens) - width + 1)
        if any(token not in ignored for token in tokens[start : start + width])
        and (width == 1 or not blocked.intersection(tokens[start : start + width]))
    }


def _target_subwords(
    text: str,
    *,
    minimum_characters: int,
    maximum_characters: int,
) -> set[str]:
    units: set[str] = set()
    for token in lexical_tokens(text):
        if len(token) < minimum_characters:
            continue
        units.add(token)
        maximum = min(maximum_characters, len(token))
        for width in range(minimum_characters, maximum + 1):
            units.update(
                token[start : start + width]
                for start in range(0, len(token) - width + 1)
            )
    return units


class SubwordAssociationAligner:
    """Align source phrases to target substrings by bidirectional association.

    Character substrings let the method recover stable stems across inflected
    target forms without a target-language tokenizer or morphology package.
    """

    def __init__(
        self,
        source_counts: Counter[str],
        target_counts: Counter[str],
        target_full_token_counts: Counter[str],
        cooccurrences: dict[str, Counter[str]],
        target_owner_scores: dict[str, dict[str, float]],
        *,
        maximum_source_words: int,
        minimum_target_characters: int,
        maximum_target_characters: int,
        ignored_source_tokens: Collection[str],
        blocked_source_boundary_tokens: Collection[str],
    ):
        self.source_counts = source_counts
        self.target_counts = target_counts
        self.target_full_token_counts = target_full_token_counts
        self.cooccurrences = cooccurrences
        self.target_owner_scores = target_owner_scores
        self.maximum_source_words = maximum_source_words
        self.minimum_target_characters = minimum_target_characters
        self.maximum_target_characters = maximum_target_characters
        self.ignored_source_tokens = frozenset(ignored_source_tokens)
        self.blocked_source_boundary_tokens = frozenset(
            blocked_source_boundary_tokens
        )

    @classmethod
    def fit(
        cls,
        bitext: Iterable[tuple[str, str]],
        *,
        maximum_source_words: int = 3,
        minimum_target_characters: int = 4,
        maximum_target_characters: int = 12,
        ignored_source_tokens: Collection[str] = (),
        blocked_source_boundary_tokens: Collection[str] = (),
    ) -> "SubwordAssociationAligner":
        if maximum_source_words < 1:
            raise ValueError("maximum_source_words must be positive")
        if minimum_target_characters < 2:
            raise ValueError("minimum_target_characters must be at least two")
        if maximum_target_characters < minimum_target_characters:
            raise ValueError("maximum target characters must not be smaller than minimum")
        source_counts: Counter[str] = Counter()
        target_counts: Counter[str] = Counter()
        target_full_token_counts: Counter[str] = Counter()
        cooccurrences: dict[str, Counter[str]] = defaultdict(Counter)
        pair_count = 0
        for source_text, target_text in bitext:
            source_units = _source_ngrams(
                source_text,
                maximum_words=maximum_source_words,
                ignored_tokens=ignored_source_tokens,
                blocked_boundary_tokens=blocked_source_boundary_tokens,
            )
            target_units = _target_subwords(
                target_text,
                minimum_characters=minimum_target_characters,
                maximum_characters=maximum_target_characters,
            )
            if not source_units or not target_units:
                continue
            pair_count += 1
            source_counts.update(source_units)
            target_counts.update(target_units)
            target_full_token_counts.update(set(lexical_tokens(target_text)))
            for source_unit in source_units:
                cooccurrences[source_unit].update(target_units)
        if pair_count < 2:
            raise ValueError("Subword association needs at least two sentence pairs")
        target_owner_scores: dict[str, dict[str, float]] = defaultdict(dict)
        for source_unit, target_counter in cooccurrences.items():
            if " " in source_unit:
                continue
            for target_unit, count in target_counter.items():
                if count < 2:
                    continue
                target_owner_scores[target_unit][source_unit] = math.sqrt(
                    (count / source_counts[source_unit])
                    * (count / target_counts[target_unit])
                )
        return cls(
            source_counts,
            target_counts,
            target_full_token_counts,
            cooccurrences,
            dict(target_owner_scores),
            maximum_source_words=maximum_source_words,
            minimum_target_characters=minimum_target_characters,
            maximum_target_characters=maximum_target_characters,
            ignored_source_tokens=ignored_source_tokens,
            blocked_source_boundary_tokens=blocked_source_boundary_tokens,
        )

    def hints(
        self,
        query: str,
        *,
        max_source_terms: int = 8,
        max_targets_per_term: int = 1,
        minimum_cooccurrences: int = 2,
        minimum_source_coverage: float = 0.5,
        minimum_target_precision: float = 0.2,
        minimum_confidence: float = 0.35,
    ) -> tuple[LexicalHint, ...]:
        query_units = _source_ngrams(
            query,
            maximum_words=self.maximum_source_words,
            ignored_tokens=self.ignored_source_tokens,
            blocked_boundary_tokens=self.blocked_source_boundary_tokens,
        )
        candidates: list[LexicalHint] = []
        for source_unit in query_units:
            source_count = self.source_counts[source_unit]
            if source_count < minimum_cooccurrences:
                continue
            target_candidates: list[tuple[str, float, float, int]] = []
            source_content_tokens = {
                token
                for token in source_unit.split()
                if token not in self.ignored_source_tokens
            }
            for target_unit, cooccurrence_count in self.cooccurrences.get(
                source_unit, {}
            ).items():
                if cooccurrence_count < minimum_cooccurrences:
                    continue
                source_coverage = cooccurrence_count / source_count
                target_precision = (
                    cooccurrence_count / self.target_counts[target_unit]
                )
                confidence = math.sqrt(source_coverage * target_precision)
                if (
                    source_coverage < minimum_source_coverage
                    or target_precision < minimum_target_precision
                    or confidence < minimum_confidence
                ):
                    continue
                owner_scores = self.target_owner_scores.get(target_unit, {})
                if owner_scores:
                    global_owner_score = max(owner_scores.values())
                    local_owner_score = max(
                        (
                            owner_scores.get(token, 0.0)
                            for token in source_content_tokens
                        ),
                        default=0.0,
                    )
                    if local_owner_score < 0.7 * global_owner_score:
                        continue
                target_candidates.append(
                    (
                        target_unit,
                        confidence,
                        source_coverage,
                        cooccurrence_count,
                    )
                )
            target_candidates.sort(
                key=lambda row: (
                    -row[1],
                    -row[2],
                    -int(row[0] in self.target_full_token_counts),
                    -len(row[0]),
                    row[0],
                )
            )
            selected: list[tuple[str, float]] = []
            for target_unit, confidence, _, _ in target_candidates:
                if any(
                    target_unit in existing or existing in target_unit
                    for existing, _ in selected
                ):
                    continue
                selected.append((target_unit, confidence))
                if len(selected) == max_targets_per_term:
                    break
            if selected:
                candidates.append(
                    LexicalHint(
                        source=source_unit,
                        targets=tuple(target for target, _ in selected),
                        confidence=max(confidence for _, confidence in selected),
                        source_sentence_count=source_count,
                    )
                )

        # Prefer a contextual phrase over a constituent unigram when both have
        # evidence, preventing e.g. "his son" from collapsing into the more
        # frequent but different "Son of Man" construction.
        candidates.sort(
            key=lambda hint: (
                -len(hint.source.split()),
                -hint.confidence,
                hint.source,
            )
        )
        selected_hints: list[LexicalHint] = []
        selected_targets: set[str] = set()
        for hint in candidates:
            padded = f" {hint.source} "
            if any(
                padded in f" {existing.source} "
                for existing in selected_hints
                if len(existing.source.split()) > len(hint.source.split())
            ):
                continue
            if any(
                target in existing or existing in target
                for target in hint.targets
                for existing in selected_targets
            ):
                continue
            selected_hints.append(hint)
            selected_targets.update(hint.targets)
            if len(selected_hints) == max_source_terms:
                break
        selected_hints.sort(key=lambda hint: (-hint.confidence, hint.source))
        return tuple(selected_hints)
