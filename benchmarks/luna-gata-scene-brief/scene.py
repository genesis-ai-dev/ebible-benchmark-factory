"""Scene-brief prompts and parsers for the Autopilot concept screen."""

from __future__ import annotations

import json
import re
from typing import Any

from ebiblebench.models import Message
from ebiblebench.retrieval import SearchResult


MODEL_ID = "openai/gpt-5.6-luna"
TARGET_LANGUAGE = "Gata' (ISO gaq, Odia script)"
SCENE_BRIEF_PLACEHOLDER = "{{SCENE_BRIEF}}"
AMBIGUITY_PLACEHOLDER = "{{AMBIGUITY_REGISTER}}"
PROMPT_VERSION = "scene-brief-v1-span-window"


def render_examples(examples: list[SearchResult]) -> str:
    lines = ["Translation pairs from this project (imitate them):"]
    for example in examples:
        lines.append(
            f"✓ {json.dumps(example.source, ensure_ascii=False)} → "
            f"{json.dumps(example.target, ensure_ascii=False)}"
        )
    return "\n".join(lines)


def number_sources(items: list[tuple[str, str]]) -> str:
    return "\n".join(
        f"{index}. [{reference}] {source}"
        for index, (reference, source) in enumerate(items, start=1)
    )


def cell_messages(
    *,
    source: str,
    examples: list[SearchResult],
) -> tuple[Message, Message]:
    system = (
        f"You are an expert translator. Translate the final source text from "
        f"English to {TARGET_LANGUAGE}. Relevant examples establish vocabulary "
        "and style. Enclose only the final translation in "
        "<translation></translation> tags. Provide no explanation."
    )
    user = (
        f"{render_examples(examples)}\n\n"
        f"Translate this next source verse:\n{source}"
    )
    return Message("system", system), Message("user", user)


def span_messages(
    *,
    items: list[tuple[str, str]],
    examples: list[SearchResult],
    target_language: str = TARGET_LANGUAGE,
) -> tuple[Message, Message]:
    system = (
        f"You translate from English into {target_language}. "
        "The translation pairs below are your PRIMARY source of truth: they carry "
        "this team's terminology, tone, register, punctuation, and stylistic "
        "conventions. This may be an ultra-low-resource language — imitate the "
        "project's own patterns above general knowledge of the language.\n\n"
        "Rules:\n"
        "1. Translate segment by segment; do not merge, split, or reorder segments.\n"
        "2. Keep names, numbers, and punctuation conventions consistent with the pairs.\n"
        "3. Output STRICT JSON only: an array like "
        '[{"i":1,"t":"<translation>"}] with one object per input segment, '
        "i matching the input number. No prose, no code fences."
    )
    user = (
        f"{render_examples(examples)}\n\n"
        f"Translate these {len(items)} segments:\n{number_sources(items)}"
    )
    return Message("system", system), Message("user", user)


def construe_messages(*, items: list[tuple[str, str]]) -> tuple[Message, Message]:
    system = (
        "You are a discourse analyst. Construe the SITUATION the given span of "
        "cells enacts: who is involved, the social relationship (tenor), and the "
        "sequence of speech-act moves.\n\n"
        'Set "closed": true ONLY if reading further context would NOT change your '
        "construal (a fixpoint test, not a confidence guess). If context you cannot "
        'see could still change it, set "closed": false and list what you need in '
        '"openQuestions". Questions that no amount of context could settle are '
        'GENUINE ambiguity — keep them in "openQuestions" and still set "closed": true.\n\n'
        "Never invent participants the cells do not evidence.\n\n"
        "Output STRICT JSON only, no prose, no code fences:\n"
        '{"situation":"…","participants":["…"],"tenor":"…","moves":["…"],'
        '"closed":true,"openQuestions":["…"]}'
    )
    cells = "\n".join(
        f"[{reference}] {source}" for reference, source in items
    )
    return Message("system", system), Message("user", f"Cells:\n{cells}")


def scene_draft_messages(
    *,
    items: list[tuple[str, str]],
    examples: list[SearchResult],
    scene_brief: str = SCENE_BRIEF_PLACEHOLDER,
    ambiguity_register: str = AMBIGUITY_PLACEHOLDER,
    target_language: str = TARGET_LANGUAGE,
) -> tuple[Message, Message]:
    register_block = (
        "\nAmbiguity register — HARD constraints. Each item below is ambiguous "
        "ON PURPOSE in the source. Your draft must keep it just as open; do NOT "
        f"resolve, clarify, or pick a reading:\n{ambiguity_register}\n"
        if ambiguity_register.strip()
        else ""
    )
    system = (
        f"You translate from English into {target_language}. You are the PERFORMER "
        "in a two-role translation pipeline: an analyzer has already construed the "
        "scene below. Work from the scene brief — translate the scene's moves, not "
        "word by word. Target-language idioms are explicitly licensed where they "
        "carry the same move with the same social force.\n\n"
        f"Scene brief: {scene_brief}\n"
        f"{register_block}"
        "Rules:\n"
        "1. Translate segment by segment; do not merge, split, or reorder segments.\n"
        "2. Keep names, numbers, and punctuation conventions consistent with the example pairs.\n"
        "3. Preserve every registered ambiguity exactly as open as the source leaves it.\n"
        "4. Output STRICT JSON only: an array like "
        '[{"i":1,"t":"<translation>"}] with one object per input segment, '
        "i matching the input number. No prose, no code fences."
    )
    user = (
        f"{render_examples(examples)}\n\n"
        f"Translate these {len(items)} segments:\n{number_sources(items)}"
    )
    return Message("system", system), Message("user", user)


def parse_json_object(content: str) -> dict[str, Any] | None:
    start = content.find("{")
    end = content.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        raw = json.loads(content[start : end + 1])
    except json.JSONDecodeError:
        return None
    return raw if isinstance(raw, dict) else None


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def parse_construal(content: str) -> dict[str, Any] | None:
    raw = parse_json_object(content)
    if raw is None:
        return None
    return {
        "situation": raw["situation"] if isinstance(raw.get("situation"), str) else "",
        "participants": _string_list(raw.get("participants")),
        "tenor": raw["tenor"] if isinstance(raw.get("tenor"), str) else "",
        "moves": _string_list(raw.get("moves")),
        "closed": raw.get("closed") is True,
        "openQuestions": _string_list(raw.get("openQuestions")),
    }


def render_scene_brief(construal: dict[str, Any]) -> str:
    participants = ", ".join(construal["participants"]) or "(none named)"
    moves = "\n".join(f"- {move}" for move in construal["moves"]) or "- (none)"
    return (
        f"Situation: {construal['situation']}\n"
        f"Participants: {participants}\n"
        f"Tenor: {construal['tenor']}\n"
        f"Moves:\n{moves}"
    )


def render_ambiguity_register(construal: dict[str, Any]) -> str:
    questions = [question.strip() for question in construal["openQuestions"] if question.strip()]
    if not questions:
        return ""
    return "\n".join(f"- [amb:{index}] {question}" for index, question in enumerate(questions, 1))


def parse_span_reply(content: str, expected: int) -> list[str]:
    start = content.find("[")
    end = content.rfind("]")
    out = [""] * expected
    if start == -1 or end <= start:
        return out
    try:
        raw = json.loads(content[start : end + 1])
    except json.JSONDecodeError:
        return out
    if not isinstance(raw, list):
        return out
    for item in raw:
        if not isinstance(item, dict):
            continue
        index = item.get("i")
        text = item.get("t")
        if isinstance(index, int) and 1 <= index <= expected and isinstance(text, str):
            out[index - 1] = text.strip()
    return out


def strip_translation_tags(text: str) -> str:
    match = re.search(r"<translation>(.*?)</translation>", text, re.I | re.S)
    if match and match.group(1).strip():
        return match.group(1).strip()
    return re.sub(r"</?translation>", "", text, flags=re.I).strip()
