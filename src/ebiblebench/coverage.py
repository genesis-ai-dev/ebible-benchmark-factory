"""Edition-level Protestant NT/OT coverage and script detection."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .canon import NT_BOOK_COUNT, NT_BOOKS, OT_BOOKS, book_code
from .corpus import valid_text

SCRIPT_RANGES: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = (
    ("Latin", ((0x0041, 0x024F), (0x0250, 0x02AF), (0x1D00, 0x1D7F), (0x1E00, 0x1EFF))),
    ("Cyrillic", ((0x0400, 0x04FF), (0x0500, 0x052F))),
    ("Arabic", ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF))),
    ("Syriac", ((0x0700, 0x074F),)),
    ("Devanagari", ((0x0900, 0x097F),)),
    ("Bengali", ((0x0980, 0x09FF),)),
    ("Gurmukhi", ((0x0A00, 0x0A7F),)),
    ("Gujarati", ((0x0A80, 0x0AFF),)),
    ("Odia", ((0x0B00, 0x0B7F),)),
    ("Tamil", ((0x0B80, 0x0BFF),)),
    ("Telugu", ((0x0C00, 0x0C7F),)),
    ("Kannada", ((0x0C80, 0x0CFF),)),
    ("Malayalam", ((0x0D00, 0x0D7F),)),
    ("Sinhala", ((0x0D80, 0x0DFF),)),
    ("Thai", ((0x0E00, 0x0E7F),)),
    ("Lao", ((0x0E80, 0x0EFF),)),
    ("Tibetan", ((0x0F00, 0x0FFF),)),
    ("Myanmar", ((0x1000, 0x109F),)),
    ("Georgian", ((0x10A0, 0x10FF),)),
    ("Ethiopic", ((0x1200, 0x137F),)),
    ("Cherokee", ((0x13A0, 0x13FF),)),
    ("Khmer", ((0x1780, 0x17FF),)),
    ("Limbu", ((0x1900, 0x194F),)),
    ("Tifinagh", ((0x2D30, 0x2D7F),)),
    ("Greek", ((0x0370, 0x03FF),)),
    ("Hebrew", ((0x0590, 0x05FF),)),
    ("Armenian", ((0x0530, 0x058F),)),
    ("Hiragana", ((0x3040, 0x309F),)),
    ("Katakana", ((0x30A0, 0x30FF),)),
    ("Hangul", ((0xAC00, 0xD7AF), (0x1100, 0x11FF))),
    ("Han", ((0x4E00, 0x9FFF),)),
)


@dataclass(frozen=True)
class EditionCoverage:
    iso: str
    filename: str
    nt_valid: int
    nt_total: int
    nt_books: int
    ot_valid: int
    ot_total: int
    valid_total: int
    line_count: int
    script: str
    aligned: bool

    @property
    def nt_fraction(self) -> float:
        return self.nt_valid / self.nt_total if self.nt_total else 0.0

    @property
    def complete_nt(self) -> bool:
        return self.aligned and self.nt_fraction >= 0.90 and self.nt_books == NT_BOOK_COUNT


def iso_from_filename(name: str) -> str:
    return name.split("-", 1)[0]


def script_of(text: str) -> str | None:
    code = ord(text)
    for name, ranges in SCRIPT_RANGES:
        if any(start <= code <= end for start, end in ranges):
            return name
    return None


def majority_script(counts: Counter[str]) -> str:
    if not counts:
        return "Unknown"
    if counts["Han"] and (counts["Hiragana"] or counts["Katakana"]):
        return "Japanese"
    return counts.most_common(1)[0][0]


def scan_edition(
    path: Path,
    books: list[str],
    *,
    nt_total: int,
    ot_total: int,
) -> EditionCoverage:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    iso = iso_from_filename(path.name)
    if len(lines) != len(books):
        return EditionCoverage(
            iso=iso,
            filename=path.name,
            nt_valid=0,
            nt_total=nt_total,
            nt_books=0,
            ot_valid=0,
            ot_total=ot_total,
            valid_total=0,
            line_count=len(lines),
            script="Unknown",
            aligned=False,
        )
    nt_valid = 0
    ot_valid = 0
    valid_total = 0
    nt_books: set[str] = set()
    scripts: Counter[str] = Counter()
    script_letters = 0
    for line, book in zip(lines, books):
        if not valid_text(line):
            continue
        valid_total += 1
        if book in NT_BOOKS:
            nt_valid += 1
            nt_books.add(book)
            if script_letters < 2000:
                for char in line:
                    if not char.isalpha():
                        continue
                    name = script_of(char)
                    if name:
                        scripts[name] += 1
                        script_letters += 1
                        if script_letters >= 2000:
                            break
        elif book in OT_BOOKS:
            ot_valid += 1
    return EditionCoverage(
        iso=iso,
        filename=path.name,
        nt_valid=nt_valid,
        nt_total=nt_total,
        nt_books=len(nt_books),
        ot_valid=ot_valid,
        ot_total=ot_total,
        valid_total=valid_total,
        line_count=len(lines),
        script=majority_script(scripts),
        aligned=True,
    )


def best_edition(editions: list[EditionCoverage]) -> EditionCoverage:
    return max(
        editions,
        key=lambda row: (row.aligned, row.nt_valid, row.valid_total, row.filename),
    )


def scan_corpus(corpus_dir: str | Path) -> tuple[list[str], dict[str, EditionCoverage]]:
    root = Path(corpus_dir).expanduser().resolve()
    vref = root / "vref.txt"
    if not vref.exists():
        raise FileNotFoundError(f"Missing verse reference file: {vref}")
    books = [book_code(line) for line in vref.read_text(encoding="utf-8").splitlines()]
    nt_total = sum(book in NT_BOOKS for book in books)
    ot_total = sum(book in OT_BOOKS for book in books)
    by_iso: dict[str, list[EditionCoverage]] = {}
    for path in sorted(root.glob("*.txt")):
        if path.name == "vref.txt":
            continue
        coverage = scan_edition(path, books, nt_total=nt_total, ot_total=ot_total)
        by_iso.setdefault(coverage.iso, []).append(coverage)
    return books, {iso: best_edition(rows) for iso, rows in by_iso.items()}
