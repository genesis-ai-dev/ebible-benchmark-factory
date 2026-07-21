"""Corpus-wide source/target association without target-script token assumptions."""

from __future__ import annotations

import math
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Collection, Sequence

from .alignment import lexical_tokens


def unicode_surface_tokens(text: str) -> tuple[str, ...]:
    """Split on whitespace/punctuation while preserving marks and join controls."""

    tokens: list[str] = []
    current: list[str] = []
    for character in unicodedata.normalize("NFC", text):
        category = unicodedata.category(character)
        if character.isspace() or category.startswith(("P", "S")):
            if current:
                tokens.append("".join(current))
                current = []
        else:
            current.append(character)
    if current:
        tokens.append("".join(current))
    return tuple(tokens)


def _clusters(token: str) -> tuple[str, ...]:
    """Conservatively group each base with following marks and format controls."""

    clusters: list[str] = []
    for character in token:
        category = unicodedata.category(character)
        if clusters and (unicodedata.combining(character) or category.startswith(("M", "C"))):
            clusters[-1] += character
        else:
            clusters.append(character)
    return tuple(clusters)


def _contains(tokens: Sequence[str], phrase: Sequence[str]) -> bool:
    width = len(phrase)
    return any(
        tuple(tokens[start : start + width]) == tuple(phrase)
        for start in range(0, len(tokens) - width + 1)
    )


@dataclass(frozen=True)
class DifferentialLexeme:
    focus: str
    feature: str
    feature_kind: str
    attested_forms: tuple[str, ...]
    source_document_frequency: int
    positive_document_frequency: int
    background_document_frequency: int
    recall: float
    precision: float
    lift: float
    score: float


@dataclass(frozen=True)
class MatchedDifferentialLexeme:
    focus: str
    feature: str
    feature_kind: str
    attested_forms: tuple[str, ...]
    source_document_frequency: int
    selected_positive_indices: tuple[int, ...]
    matched_control_indices: tuple[int, ...]
    positive_document_frequency: int
    control_document_frequency: int
    background_document_frequency: int
    recall: float
    control_rate: float
    global_precision: float
    matched_lift: float
    mean_query_positive_similarity: float
    mean_positive_control_similarity: float
    score: float


class DifferentialLexicon:
    """Induce high-association target strings from repeated parallel evidence."""

    def __init__(self, rows: Sequence[tuple[int, str, str]]):
        if len(rows) < 4:
            raise ValueError("Differential lexicon needs at least four rows")
        if len({row[0] for row in rows}) != len(rows):
            raise ValueError("Parallel evidence indices must be unique")
        self.rows = tuple(rows)
        self.source_tokens = {
            index: lexical_tokens(source) for index, source, _ in rows
        }
        self.target_tokens = {
            index: unicode_surface_tokens(target) for index, _, target in rows
        }
        source_document_frequency: Counter[str] = Counter()
        for tokens in self.source_tokens.values():
            source_document_frequency.update(set(tokens))
        count = len(rows)
        self.idf = {
            token: math.log((count + 1) / (frequency + 1)) + 1.0
            for token, frequency in source_document_frequency.items()
        }
        self.default_idf = math.log(count + 1) + 1.0

    @staticmethod
    def _features(tokens: Sequence[str], minimum_prefix_clusters: int):
        features: set[tuple[str, str]] = set()
        for token in tokens:
            if len(_clusters(token)) < 2:
                continue
            features.add(("token", token))
            clusters = _clusters(token)
            for width in range(minimum_prefix_clusters, len(clusters)):
                features.add(("prefix", "".join(clusters[:width])))
        return features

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

    @staticmethod
    def _without(tokens: Sequence[str], phrase: Sequence[str]) -> tuple[str, ...]:
        width = len(phrase)
        for start in range(0, len(tokens) - width + 1):
            if tuple(tokens[start : start + width]) == tuple(phrase):
                return tuple(tokens[:start]) + tuple(tokens[start + width :])
        return tuple(tokens)

    def induce(
        self,
        focus: str,
        *,
        excluded_indices: Collection[int] = (),
        minimum_source_documents: int = 4,
        minimum_positive_documents: int = 3,
        minimum_recall: float = 0.50,
        minimum_precision: float = 0.35,
        minimum_lift: float = 3.0,
        maximum_background_fraction: float = 0.15,
        minimum_prefix_clusters: int = 3,
    ) -> DifferentialLexeme | None:
        excluded = set(excluded_indices)
        allowed = [row[0] for row in self.rows if row[0] not in excluded]
        phrase = lexical_tokens(focus)
        if not phrase:
            return None
        positives = {
            index for index in allowed if _contains(self.source_tokens[index], phrase)
        }
        if len(positives) < minimum_source_documents:
            return None

        document_features = {
            index: self._features(self.target_tokens[index], minimum_prefix_clusters)
            for index in allowed
        }
        candidates = set().union(*(document_features[index] for index in positives))
        ranked: list[tuple[float, int, str, str, dict]] = []
        for kind, feature in candidates:
            feature_docs = {
                index for index in allowed if (kind, feature) in document_features[index]
            }
            positive_df = len(feature_docs.intersection(positives))
            background_df = len(feature_docs.difference(positives))
            if positive_df < minimum_positive_documents:
                continue
            recall = positive_df / len(positives)
            precision = positive_df / len(feature_docs)
            feature_rate = len(feature_docs) / len(allowed)
            lift = recall / feature_rate
            if (
                recall < minimum_recall
                or precision < minimum_precision
                or lift < minimum_lift
                or background_df / len(allowed) > maximum_background_fraction
            ):
                continue
            f1 = 2 * precision * recall / (precision + recall)
            score = f1 * math.log2(1.0 + lift)
            forms = Counter(
                token
                for index in positives
                for token in set(self.target_tokens[index])
                if (token == feature if kind == "token" else token.startswith(feature))
            )
            attested = tuple(
                form for form, _ in sorted(forms.items(), key=lambda item: (-item[1], item[0]))[:3]
            )
            ranked.append(
                (
                    score,
                    len(_clusters(feature)),
                    kind,
                    feature,
                    {
                        "forms": attested,
                        "positive_df": positive_df,
                        "background_df": background_df,
                        "recall": recall,
                        "precision": precision,
                        "lift": lift,
                    },
                )
            )
        if not ranked:
            return None
        ranked.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
        score, _, kind, feature, details = ranked[0]
        return DifferentialLexeme(
            focus=" ".join(phrase),
            feature=feature,
            feature_kind=kind,
            attested_forms=details["forms"],
            source_document_frequency=len(positives),
            positive_document_frequency=details["positive_df"],
            background_document_frequency=details["background_df"],
            recall=details["recall"],
            precision=details["precision"],
            lift=details["lift"],
            score=score,
        )

    def induce_matched(
        self,
        query: str,
        focus: str,
        *,
        excluded_indices: Collection[int] = (),
        maximum_positive_documents: int = 8,
        minimum_source_documents: int = 4,
        minimum_positive_documents: int = 3,
        minimum_recall: float = 0.50,
        maximum_control_rate: float = 0.25,
        minimum_global_precision: float = 0.20,
        minimum_matched_lift: float = 3.0,
        maximum_background_fraction: float = 0.15,
        minimum_query_positive_similarity: float = 0.08,
        minimum_score: float = 0.90,
        minimum_prefix_clusters: int = 3,
    ) -> MatchedDifferentialLexeme | None:
        """Induce a target feature from repeated WITH rows and matched controls.

        Both the positive ranking and one-to-one control assignment use source
        text only. Target strings enter only after those row identities freeze.
        """

        if maximum_positive_documents < minimum_source_documents:
            raise ValueError("maximum_positive_documents is below the minimum")
        excluded = set(excluded_indices)
        allowed = [row[0] for row in self.rows if row[0] not in excluded]
        phrase = lexical_tokens(focus)
        if not phrase:
            return None
        positive_pool = [
            index for index in allowed if _contains(self.source_tokens[index], phrase)
        ]
        if len(positive_pool) < minimum_source_documents:
            return None
        masked_query = self._vector(self._without(lexical_tokens(query), phrase))
        positive_rank = sorted(
            (
                self._cosine(
                    masked_query,
                    self._vector(self._without(self.source_tokens[index], phrase)),
                ),
                index,
            )
            for index in positive_pool
        )
        positive_rank.sort(key=lambda item: (-item[0], item[1]))
        selected_with_scores = positive_rank[:maximum_positive_documents]
        positives = tuple(index for _, index in selected_with_scores)
        mean_query_similarity = sum(
            similarity for similarity, _ in selected_with_scores
        ) / len(selected_with_scores)
        if mean_query_similarity < minimum_query_positive_similarity:
            return None

        negative_pool = [
            index for index in allowed if not _contains(self.source_tokens[index], phrase)
        ]
        pair_candidates = []
        for positive in positives:
            masked_positive = self._vector(
                self._without(self.source_tokens[positive], phrase)
            )
            for negative in negative_pool:
                similarity = (
                    self._cosine(masked_positive, self._vector(self.source_tokens[negative]))
                    + self._cosine(masked_query, self._vector(self.source_tokens[negative]))
                ) / 2.0
                pair_candidates.append((similarity, positive, negative))
        pair_candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        assigned_positives: set[int] = set()
        assigned_negatives: set[int] = set()
        controls_by_positive: dict[int, tuple[int, float]] = {}
        for similarity, positive, negative in pair_candidates:
            if positive in assigned_positives or negative in assigned_negatives:
                continue
            assigned_positives.add(positive)
            assigned_negatives.add(negative)
            controls_by_positive[positive] = (negative, similarity)
            if len(assigned_positives) == len(positives):
                break
        if len(controls_by_positive) != len(positives):
            return None
        controls = tuple(controls_by_positive[index][0] for index in positives)

        document_features = {
            index: self._features(self.target_tokens[index], minimum_prefix_clusters)
            for index in allowed
        }
        candidates = set().union(*(document_features[index] for index in positives))
        ranked: list[tuple[float, int, str, str, dict]] = []
        for kind, feature in candidates:
            positive_df = sum(
                (kind, feature) in document_features[index] for index in positives
            )
            control_df = sum(
                (kind, feature) in document_features[index] for index in controls
            )
            if positive_df < minimum_positive_documents:
                continue
            recall = positive_df / len(positives)
            control_rate = control_df / len(controls)
            feature_docs = {
                index for index in allowed if (kind, feature) in document_features[index]
            }
            positive_pool_feature_df = len(feature_docs.intersection(positive_pool))
            background_df = len(feature_docs.difference(positive_pool))
            global_precision = positive_pool_feature_df / len(feature_docs)
            matched_lift = (positive_df + 0.5) / (control_df + 0.5)
            if (
                recall < minimum_recall
                or control_rate > maximum_control_rate
                or global_precision < minimum_global_precision
                or matched_lift < minimum_matched_lift
                or background_df / len(allowed) > maximum_background_fraction
            ):
                continue
            score = (
                recall
                * (1.0 - control_rate)
                * math.sqrt(global_precision)
                * math.log2(1.0 + matched_lift)
            )
            if score < minimum_score:
                continue
            forms = Counter(
                token
                for index in positives
                for token in set(self.target_tokens[index])
                if (token == feature if kind == "token" else token.startswith(feature))
            )
            attested = tuple(
                form for form, _ in sorted(forms.items(), key=lambda item: (-item[1], item[0]))[:3]
            )
            ranked.append(
                (
                    score,
                    len(_clusters(feature)),
                    kind,
                    feature,
                    {
                        "forms": attested,
                        "positive_df": positive_df,
                        "control_df": control_df,
                        "background_df": background_df,
                        "recall": recall,
                        "control_rate": control_rate,
                        "global_precision": global_precision,
                        "matched_lift": matched_lift,
                    },
                )
            )
        if not ranked:
            return None
        ranked.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
        score, _, kind, feature, details = ranked[0]
        return MatchedDifferentialLexeme(
            focus=" ".join(phrase),
            feature=feature,
            feature_kind=kind,
            attested_forms=details["forms"],
            source_document_frequency=len(positive_pool),
            selected_positive_indices=positives,
            matched_control_indices=controls,
            positive_document_frequency=details["positive_df"],
            control_document_frequency=details["control_df"],
            background_document_frequency=details["background_df"],
            recall=details["recall"],
            control_rate=details["control_rate"],
            global_precision=details["global_precision"],
            matched_lift=details["matched_lift"],
            mean_query_positive_similarity=mean_query_similarity,
            mean_positive_control_similarity=sum(
                controls_by_positive[index][1] for index in positives
            )
            / len(positives),
            score=score,
        )
