"""Load aligned, one-verse-per-line eBible corpora."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


INVALID_VALUES = {"<range>", "<empty>", "<blank>", "<missing>"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    text = text.casefold()
    text = re.sub(r"[^\w\s]", "", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def valid_text(text: str) -> bool:
    normalized = text.casefold().strip()
    return bool(normalized) and normalized not in INVALID_VALUES and not bool(
        re.fullmatch(r"<[^>]+>", normalized)
    )


@dataclass(frozen=True)
class CorpusRecord:
    index: int
    line_number: int
    verse_reference: str
    source: str
    target: str


class CorpusPair:
    """An aligned source/target corpus with stable zero-based indices."""

    def __init__(
        self,
        source_path: Path,
        target_path: Path,
        source_lines: list[str],
        target_lines: list[str],
        verse_references: list[str],
    ):
        if len(source_lines) != len(target_lines):
            raise ValueError(
                "Source and target files must have the same line count: "
                f"{len(source_lines)} != {len(target_lines)}"
            )
        if len(verse_references) != len(source_lines):
            raise ValueError(
                "Verse-reference count must match the corpus line count: "
                f"{len(verse_references)} != {len(source_lines)}"
            )
        self.source_path = source_path.resolve()
        self.target_path = target_path.resolve()
        self.source_lines = source_lines
        self.target_lines = target_lines
        self.verse_references = verse_references
        self.valid_indices = tuple(
            index
            for index, (source, target) in enumerate(zip(source_lines, target_lines))
            if source.strip() and valid_text(target)
        )
        self.valid_index_set = frozenset(self.valid_indices)
        if not self.valid_indices:
            raise ValueError("Corpus contains no valid aligned pairs")

    @classmethod
    def load(
        cls,
        source_file: str | Path,
        target_file: str | Path,
        verse_reference_file: str | Path | None = None,
    ) -> "CorpusPair":
        source_path = Path(source_file).expanduser()
        target_path = Path(target_file).expanduser()
        source = source_path.read_text(encoding="utf-8").splitlines()
        target = target_path.read_text(encoding="utf-8").splitlines()
        if verse_reference_file is None:
            references = [f"LINE:{line_number}" for line_number in range(1, len(source) + 1)]
        else:
            references = Path(verse_reference_file).expanduser().read_text(
                encoding="utf-8"
            ).splitlines()
        return cls(source_path, target_path, source, target, references)

    @property
    def line_count(self) -> int:
        return len(self.source_lines)

    @property
    def valid_pair_count(self) -> int:
        return len(self.valid_indices)

    def record(self, index: int) -> CorpusRecord:
        if index < 0 or index >= self.line_count:
            raise IndexError(index)
        return CorpusRecord(
            index=index,
            line_number=index + 1,
            verse_reference=self.verse_references[index],
            source=self.source_lines[index].strip(),
            target=self.target_lines[index].strip(),
        )

    def records(self, indices: Iterable[int]) -> list[CorpusRecord]:
        return [self.record(index) for index in indices]

    def hashes(self) -> dict[str, str]:
        return {
            "source_sha256": file_sha256(self.source_path),
            "target_sha256": file_sha256(self.target_path),
            "verse_references_sha256": hashlib.sha256(
                "\n".join(self.verse_references).encode("utf-8")
            ).hexdigest(),
        }
