"""Deterministic, leakage-aware corpus sampling."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Iterable, Sequence

from .corpus import CorpusPair, normalize_text


def stable_seed(*parts: object) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:16], 16)


def sample_approved_pool(corpus: CorpusPair, size: int, seed: int) -> frozenset[int]:
    if size < 1 or size >= corpus.valid_pair_count:
        raise ValueError("Approved-pool size must be positive and smaller than the corpus")
    return frozenset(random.Random(seed).sample(list(corpus.valid_indices), size))


def sample_evaluation_indices(
    corpus: CorpusPair,
    size: int,
    seed: int,
    *,
    excluded_indices: Iterable[int] = (),
    minimum_source_words: int = 4,
) -> tuple[int, ...]:
    excluded = set(excluded_indices)
    eligible = [
        index
        for index in corpus.valid_indices
        if index not in excluded
        and len(normalize_text(corpus.source_lines[index]).split()) >= minimum_source_words
    ]
    if len(eligible) < size:
        raise ValueError(f"Requested {size} evaluation items but only {len(eligible)} qualify")
    return tuple(random.Random(seed).sample(eligible, size))


def chapter_key(reference: str) -> str:
    return reference.rsplit(":", 1)[0]


@dataclass(frozen=True)
class PassageWindow:
    unit_number: int
    history_indices: tuple[int, ...]
    target_index: int
    chapter: str


def sample_passage_windows(
    corpus: CorpusPair,
    count: int,
    history_length: int,
    seed: int,
    *,
    excluded_indices: Iterable[int] = (),
    minimum_source_words: int = 4,
    require_same_chapter: bool = True,
) -> tuple[PassageWindow, ...]:
    if history_length < 1:
        raise ValueError("history_length must be positive")
    excluded = set(excluded_indices)
    valid = corpus.valid_index_set
    width = history_length + 1
    candidates: list[int] = []
    for start in corpus.valid_indices:
        indices = tuple(range(start, start + width))
        if not all(index in valid and index not in excluded for index in indices):
            continue
        if require_same_chapter and len(
            {chapter_key(corpus.verse_references[index]) for index in indices}
        ) != 1:
            continue
        if len(normalize_text(corpus.source_lines[indices[-1]]).split()) < minimum_source_words:
            continue
        candidates.append(start)
    random.Random(seed).shuffle(candidates)
    selected: list[PassageWindow] = []
    used: set[int] = set()
    for start in candidates:
        indices = tuple(range(start, start + width))
        if used.intersection(indices):
            continue
        selected.append(
            PassageWindow(
                unit_number=len(selected),
                history_indices=indices[:-1],
                target_index=indices[-1],
                chapter=chapter_key(corpus.verse_references[indices[-1]]),
            )
        )
        used.update(indices)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"Requested {count} windows but could select only {len(selected)}")
    return tuple(selected)
