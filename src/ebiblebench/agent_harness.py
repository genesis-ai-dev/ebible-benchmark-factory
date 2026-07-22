"""Utilities for leakage-audited, project-level translation-agent evaluations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence


MASK_PREFIX = "<TRANSLATE_THIS_LINE"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mask_target_lines(
    target_lines: Sequence[str],
    tasks: Sequence[Mapping[str, object]],
) -> list[str]:
    """Replace only assigned held-out target lines with stable markers."""

    masked = list(target_lines)
    seen: set[int] = set()
    for task in tasks:
        index = int(task["target_index"])
        if index in seen:
            raise ValueError(f"Duplicate target index: {index}")
        if index < 0 or index >= len(masked):
            raise IndexError(index)
        seen.add(index)
        reference = str(task["verse_reference"])
        masked[index] = (
            f"{MASK_PREFIX} line={index + 1} reference={reference}>"
        )
    return masked


def mask_reference_duplicates(
    target_lines: Sequence[str],
    references: Iterable[str],
) -> tuple[list[str], list[int]]:
    """Mask any remaining line that contains a held-out reference verbatim."""

    masked = list(target_lines)
    held_out = [reference for reference in references if reference]
    duplicate_indices = []
    for index, line in enumerate(masked):
        if line.startswith(MASK_PREFIX):
            continue
        if any(reference in line for reference in held_out):
            masked[index] = f"<REDACTED_HELDOUT_DUPLICATE line={index + 1}>"
            duplicate_indices.append(index)
    return masked, duplicate_indices


def write_text_lines(path: Path, lines: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def project_file_manifest(
    root: Path,
    *,
    ignored_parts: Iterable[str] = (".runner", "__pycache__"),
) -> dict[str, dict[str, object]]:
    ignored = set(ignored_parts)
    files: dict[str, dict[str, object]] = {}
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root)
        if any(part in ignored for part in relative.parts):
            continue
        payload = path.read_bytes()
        files[relative.as_posix()] = {
            "bytes": len(payload),
            "sha256": sha256_bytes(payload),
        }
    return files


def find_reference_leaks(
    root: Path,
    references: Mapping[str, str],
    *,
    ignored_parts: Iterable[str] = (".runner", "__pycache__"),
) -> list[dict[str, str]]:
    """Find verbatim held-out references in agent-visible UTF-8 project files."""

    ignored = set(ignored_parts)
    leaks: list[dict[str, str]] = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root)
        if any(part in ignored for part in relative.parts):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for task_id, reference in references.items():
            if reference and reference in text:
                leaks.append({"task_id": task_id, "file": relative.as_posix()})
    return leaks


def validate_translation_payload(
    payload: Mapping[str, object],
    tasks: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    translations = payload.get("translations")
    if not isinstance(translations, list):
        raise ValueError("Final payload must contain a translations array")
    expected = {
        int(task["line_number"]): str(task["verse_reference"])
        for task in tasks
    }
    if len(translations) != len(expected):
        raise ValueError(
            f"Expected {len(expected)} translations; got {len(translations)}"
        )
    normalized: list[dict[str, object]] = []
    seen: set[int] = set()
    for row in translations:
        if not isinstance(row, Mapping):
            raise ValueError("Every translation must be an object")
        line_number = int(row["line_number"])
        verse_reference = str(row["verse_reference"])
        translation = str(row["translation"]).strip()
        if line_number in seen:
            raise ValueError(f"Duplicate translated line: {line_number}")
        if expected.get(line_number) != verse_reference:
            raise ValueError(
                f"Unexpected line/reference pair: {line_number} {verse_reference}"
            )
        if not translation or translation.startswith(MASK_PREFIX):
            raise ValueError(f"Empty translation for line {line_number}")
        seen.add(line_number)
        normalized.append(
            {
                "line_number": line_number,
                "verse_reference": verse_reference,
                "translation": translation,
            }
        )
    if seen != set(expected):
        raise ValueError("Translated line set does not match the assigned tasks")
    return sorted(normalized, key=lambda row: int(row["line_number"]))


def summarize_codex_events(events: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Extract stable usage and tool diagnostics from Codex JSONL events."""

    usage: dict[str, object] = {}
    thread_id = ""
    tool_items: list[dict[str, object]] = []
    errors: list[str] = []
    for event in events:
        event_type = str(event.get("type", ""))
        if event_type == "thread.started":
            thread_id = str(event.get("thread_id", event.get("threadId", "")))
        if event_type in {"turn.completed", "turn.failed"} and isinstance(
            event.get("usage"), Mapping
        ):
            usage = dict(event["usage"])
        item = event.get("item")
        if isinstance(item, Mapping):
            item_type = str(item.get("type", ""))
            if item_type in {
                "command_execution",
                "file_change",
                "mcp_tool_call",
                "web_search",
                "collaboration_tool_call",
            }:
                tool_items.append(
                    {
                        "event": event_type,
                        "type": item_type,
                        "command": item.get("command"),
                        "status": item.get("status"),
                    }
                )
        if event_type.endswith("failed") or event_type == "error":
            errors.append(json.dumps(event, ensure_ascii=False, sort_keys=True))
    return {
        "thread_id": thread_id,
        "usage": usage,
        "tool_calls": tool_items,
        "tool_call_count": len(tool_items),
        "errors": errors,
    }
