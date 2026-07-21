"""Parsing and conservative attestation for model-induced glossary entries."""

from __future__ import annotations

import re
import unicodedata


ENTRY_RE = re.compile(r"^\s*(\d+)\s*\|\|\s*(.*?)\s*$")


def parse_numbered_glossary(text: str, expected_count: int) -> tuple[str | None, ...]:
    """Parse ``N || FORM`` rows, mapping a case-insensitive SKIP to ``None``."""

    if expected_count < 1:
        raise ValueError("expected_count must be positive")
    entries: dict[int, str | None] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        match = ENTRY_RE.fullmatch(line)
        if not match:
            raise ValueError(f"Malformed glossary row: {line!r}")
        number = int(match.group(1))
        if number < 1 or number > expected_count or number in entries:
            raise ValueError(f"Unexpected or duplicate glossary number: {number}")
        value = match.group(2).strip()
        entries[number] = None if value.casefold() == "skip" else value
    if set(entries) != set(range(1, expected_count + 1)):
        raise ValueError("Glossary output does not contain every numbered row")
    return tuple(entries[number] for number in range(1, expected_count + 1))


def attest_contiguous_form(
    candidate: str | None,
    approved_target: str,
    *,
    maximum_words: int = 8,
    maximum_characters: int = 80,
) -> str | None:
    """Return an NFC-normalized form only if it is a compact literal substring."""

    if candidate is None:
        return None
    form = unicodedata.normalize("NFC", candidate.strip())
    target = unicodedata.normalize("NFC", approved_target)
    if not form or "\n" in form or "\r" in form:
        return None
    if len(form) > maximum_characters or len(form.split()) > maximum_words:
        return None
    return form if form in target else None
