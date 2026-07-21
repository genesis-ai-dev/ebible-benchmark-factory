"""Prompt construction helpers with explicit source retention."""

from __future__ import annotations

import re
from typing import Iterable, Sequence

from .corpus import CorpusPair
from .models import Message
from .retrieval import SearchResult


def parse_tagged_output(text: str, tag: str | None = "translation") -> str:
    if not tag:
        return text.strip()
    match = re.search(rf"<{re.escape(tag)}>(.*?)</{re.escape(tag)}>", text, re.I | re.S)
    if match:
        tagged = match.group(1).strip()
        if tagged:
            return tagged
        # Some providers occasionally emit the requested translation before an
        # empty tag pair. Preserve that otherwise-valid outer text rather than
        # turning the whole completion into an empty hypothesis.
        outside = (text[: match.start()] + text[match.end() :]).strip()
        if outside:
            return re.sub(
                rf"</?{re.escape(tag)}>", "", outside, flags=re.I
            ).strip()
    return re.sub(rf"</?{re.escape(tag)}>", "", text, flags=re.I).strip()


def has_tagged_output(text: str, tag: str | None) -> bool:
    if not tag:
        return True
    return bool(
        re.search(rf"<{re.escape(tag)}>.*?</{re.escape(tag)}>", text, re.I | re.S)
    )


def translation_messages(
    *,
    corpus: CorpusPair,
    target_index: int,
    examples: Sequence[SearchResult],
    history_indices: Sequence[int] = (),
    instruction: str = "",
    include_history_source: bool = True,
    include_history_target: bool = True,
    source_language: str | None = None,
    target_language: str | None = None,
) -> tuple[Message, Message]:
    source_name = source_language or corpus.source_path.stem
    target_name = target_language or corpus.target_path.stem
    system = (
        f"You are an expert translator. Translate the final source text from "
        f"{source_name} to {target_name}. Relevant examples establish vocabulary "
        "and style; preceding context establishes local discourse and must not "
        "itself be translated. Enclose only the final translation in "
        "<translation></translation> tags. Provide no explanation."
    )
    if instruction.strip():
        system += "\n" + instruction.strip()

    sections: list[str] = []
    if examples:
        sections.append("Relevant approved translation examples:")
        for number, example in enumerate(examples, 1):
            sections.append(
                f"Example {number}:\nSource: {example.source}\nTranslation: {example.target}"
            )
    if history_indices:
        sections.append("Immediately preceding passage context, in chronological order:")
        for number, index in enumerate(history_indices, 1):
            fields = [f"Previous verse {number}:"]
            if include_history_source:
                fields.append(f"Source: {corpus.source_lines[index].strip()}")
            if include_history_target:
                fields.append(f"Translation: {corpus.target_lines[index].strip()}")
            sections.append("\n".join(fields))
    final_source = corpus.source_lines[target_index].strip()
    sections.append(f"Translate this next source verse:\n{final_source}")
    return Message("system", system), Message("user", "\n\n".join(sections))


def flatten_messages(messages: Iterable[Message]) -> str:
    return "\n\n".join(f"[{message.role}]\n{message.content}" for message in messages)
