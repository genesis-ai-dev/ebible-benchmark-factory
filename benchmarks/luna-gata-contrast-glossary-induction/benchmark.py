"""Induce compact Gata' forms from frozen source-only contrast evidence."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.models import Message, TrialSpec


MODEL_ID = "openai/gpt-5.6-luna"


def _load_checked(plan: dict, name: str):
    item = plan["frozen_inputs"][name]
    path = (Path(__file__).parent / item["file"]).resolve()
    if file_sha256(path) != item["sha256"]:
        raise ValueError(f"Frozen input changed: {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _highlight(source: str, focus: str) -> str:
    words = focus.split()
    between = r"(?:[^\w]+)"
    pattern = re.compile(
        rf"(?i)(?<!\w)({between.join(re.escape(word) for word in words)})(?!\w)"
    )
    highlighted, count = pattern.subn(r"*\g<1>*", source)
    if count < 1:
        raise ValueError(f"Focus {focus!r} is absent from positive source")
    return highlighted


def _messages(record, evidence: list[dict], corpus) -> tuple[Message, Message]:
    system = Message(
        "system",
        "You are a cautious bilingual corpus analyst for English and Gata' "
        "(ISO gaq, Odia script). This is terminology analysis, not a translation "
        "request. For each numbered contrast, identify a short contiguous Gata' "
        "span in the WITH translation that most likely realizes the English focus. "
        "The WITHOUT row helps distinguish shared background wording. Copy the span "
        "exactly from that WITH translation: never rewrite, normalize, combine "
        "noncontiguous pieces, or invent a form. Use SKIP whenever the evidence is "
        "ambiguous. Return exactly one row per contrast as `N || FORM` or `N || "
        "SKIP`, enclosed in <glossary></glossary>. No explanation.",
    )
    sections = [
        "Later translation source (sense context only; do not translate it here):",
        record.source,
        "",
        "Frozen source-only contrast evidence:",
    ]
    for number, row in enumerate(evidence, 1):
        sections.extend(
            [
                "",
                f"Contrast {number}",
                f"English focus: {row['focus']}",
                "WITH focus:",
                f"Source: {_highlight(corpus.source_lines[row['positive_index']], row['focus'])}",
                f"Translation: {corpus.target_lines[row['positive_index']].strip()}",
                "MATCHED WITHOUT focus:",
                f"Source: {corpus.source_lines[row['negative_index']].strip()}",
                f"Translation: {corpus.target_lines[row['negative_index']].strip()}",
            ]
        )
    sections.extend(["", "Required output:", "<glossary>", "1 || ...", "2 || ...", "3 || ...", "</glossary>"])
    return system, Message("user", "\n".join(sections))


def build_trials(context):
    plan = context.plan.data
    execution = plan["execution"]
    if execution["model"] != MODEL_ID or execution.get("reasoning_effort") != "none":
        raise ValueError("Induction requires exact Luna with reasoning disabled")
    if execution.get("temperature") is not None:
        raise ValueError("Temperature must be omitted")
    manifest = _load_checked(plan, "evidence_manifest")
    expected = {int(row["target_index"]): row for row in manifest["rows"]}
    if len(context.units) != 10 or set(expected) != {
        unit.target_index for unit in context.units
    }:
        raise ValueError("Induction units differ from frozen contrast evidence")

    trials = []
    for unit in context.units:
        record = context.corpus.record(unit.target_index)
        evidence = expected[unit.target_index]["evidence"]
        if len(evidence) != 3:
            raise ValueError(f"Expected three contrasts for {unit.unit_id}")
        trials.append(
            TrialSpec(
                trial_id=f"glossary_induction|{unit.unit_id}",
                unit_id=unit.unit_id,
                arm="glossary_induction",
                model=MODEL_ID,
                messages=_messages(record, evidence, context.corpus),
                source_text=record.source,
                reference_text=record.target,
                line_number=record.line_number,
                output_tag="glossary",
                require_output_tag=True,
                temperature=None,
                max_tokens=int(execution["max_tokens"]),
                reasoning_effort="none",
                metadata={
                    "target_index": unit.target_index,
                    "verse_reference": record.verse_reference,
                    "language_code": "gaq",
                    "stage": "terminology_induction_not_translation",
                    "contrast_evidence": evidence,
                    "gold_evaluation_target_in_prompt": False,
                    "posthoc_development": True,
                },
            )
        )
    if len(trials) != 10:
        raise ValueError(f"Expected ten induction calls; got {len(trials)}")
    return trials
