"""Paired Usarufa pilot for corpus-only lexical alignment hints."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

from ebiblebench.alignment import (
    IBM1LexicalAligner,
    LexicalHint,
    SubwordAssociationAligner,
)
from ebiblebench.corpus import file_sha256
from ebiblebench.models import Message, TrialSpec


MODEL_ID = "openai/gpt-5.6-luna"

# The source language is fixed to English. This filter removes grammatical
# function words before alignment; it contains no Usarufa knowledge.
ENGLISH_FUNCTION_WORDS = frozenset(
    """
    a an and are as at be been being but by did do does for from had has have
    he her hers him his i in into is it its let may me my no nor not of on one
    or our ours she should so than that the their theirs them then there these
    they this those through to us was we were what when where which while who
    whom whose why will with you your yours
    """.split()
)
ENGLISH_COORDINATORS = frozenset({"and", "but", "nor", "or"})


def _parent_rows(plan: dict) -> dict[int, dict]:
    parent = plan["extension_parent"]
    path = (Path(__file__).parent / parent["trials_file"]).resolve()
    if file_sha256(path) != parent["trials_sha256"]:
        raise ValueError("Stored Luna profile evidence changed")
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    selected = {
        int(row["metadata"]["target_index"]): row
        for row in rows
        if row["metadata"]["language_code"] == "usa"
    }
    if len(selected) != 5:
        raise ValueError("Parent run must contain five Usarufa rows")
    return selected


def _alignment_section(hints: tuple[LexicalHint, ...]) -> str:
    lines = [
        "Potential phrase-to-word-stem correspondences mined automatically from "
        "600 approved parallel verses. They are fallible corpus evidence, not "
        "definitions; use a hint only when it fits the final source context:"
    ]
    for hint in hints:
        targets = ", ".join(f'“{target}”' for target in hint.targets)
        lines.append(
            f'- English “{hint.source}” ↔ possible Usarufa form containing {targets}'
        )
    return "\n".join(lines)


def _add_alignment_section(
    messages: tuple[Message, Message], hints: tuple[LexicalHint, ...]
) -> tuple[Message, Message]:
    if not hints:
        return messages
    user = messages[1]
    return messages[0], Message(
        "user", f"{_alignment_section(hints)}\n\n{user.content}"
    )


def _merge_hints(
    ibm_hints: tuple[LexicalHint, ...],
    subword_hints: tuple[LexicalHint, ...],
    *,
    minimum_subword_unigram_confidence: float,
    maximum: int,
) -> tuple[LexicalHint, ...]:
    contextual_subwords = [
        hint
        for hint in subword_hints
        if len(hint.source.split()) > 1
    ]
    contextual_subwords.sort(
        key=lambda hint: (-len(hint.source.split()), -hint.confidence, hint.source)
    )
    strong_subword_unigrams = [
        hint
        for hint in subword_hints
        if len(hint.source.split()) == 1
        and hint.confidence >= minimum_subword_unigram_confidence
    ]
    strong_subword_unigrams.sort(key=lambda hint: (-hint.confidence, hint.source))
    merged: list[LexicalHint] = []
    targets: set[str] = set()
    sources: set[str] = set()
    for hint in [*contextual_subwords, *ibm_hints, *strong_subword_unigrams]:
        if hint.source in sources:
            continue
        if any(
            len(existing.source.split()) > len(hint.source.split())
            and f" {hint.source} " in f" {existing.source} "
            for existing in merged
        ):
            continue
        if any(
            target in existing or existing in target
            for target in hint.targets
            for existing in targets
        ):
            continue
        merged.append(hint)
        sources.add(hint.source)
        targets.update(hint.targets)
        if len(merged) == maximum:
            break
    merged.sort(key=lambda hint: (-hint.confidence, hint.source))
    return tuple(merged)


def build_trials(context):
    plan = context.plan.data
    execution = plan["execution"]
    if execution["model"] != MODEL_ID:
        raise ValueError("Pilot is frozen to exact GPT-5.6 Luna")
    if execution.get("reasoning_effort") != "none":
        raise ValueError("Pilot requires reasoning disabled")
    if execution.get("temperature") is not None:
        raise ValueError("Pilot requires temperature omission")
    if len(context.units) != 5 or len(context.approved_pool) != 600:
        raise ValueError("Pilot requires the frozen five verses and 600-pair pool")

    parent_rows = _parent_rows(plan)
    config = plan["alignment"]
    bitext = [
        (
            context.corpus.source_lines[index],
            context.corpus.target_lines[index],
        )
        for index in sorted(context.approved_pool)
    ]
    ibm_aligner = IBM1LexicalAligner.fit(
        bitext,
        iterations=int(config["ibm_iterations"]),
    )
    subword_aligner = SubwordAssociationAligner.fit(
        bitext,
        maximum_source_words=int(config["maximum_source_words"]),
        minimum_target_characters=int(config["minimum_target_characters"]),
        maximum_target_characters=int(config["maximum_target_characters"]),
        ignored_source_tokens=ENGLISH_FUNCTION_WORDS,
        blocked_source_boundary_tokens=ENGLISH_COORDINATORS,
    )
    trials = []
    for unit in context.units:
        record = context.corpus.record(unit.target_index)
        parent = parent_rows[unit.target_index]
        example_indices = [
            int(index) for index in parent["metadata"]["example_indices"]
        ]
        if len(example_indices) != int(plan["retrieval"]["examples"]):
            raise ValueError(f"Stored example count changed for {record.verse_reference}")
        if not set(example_indices).issubset(context.approved_pool):
            raise ValueError(f"Stored example is outside the approved pool")
        base_messages = tuple(
            Message(str(message["role"]), str(message["content"]))
            for message in parent["messages"]
        )
        base_trial = TrialSpec(
            trial_id=f"baseline|{unit.unit_id}",
            unit_id=unit.unit_id,
            arm="baseline",
            model=MODEL_ID,
            messages=base_messages,
            source_text=record.source,
            reference_text=record.target,
            line_number=record.line_number,
            temperature=None,
            max_tokens=int(execution["max_tokens"]),
            reasoning_effort="none",
            metadata={
                "target_index": unit.target_index,
                "verse_reference": record.verse_reference,
                "example_indices": example_indices,
                "retrieved_example_count": len(example_indices),
                "retrieval_strategy": "branching",
                "language_code": "usa",
                "language_name": "Usarufa",
                "alignment_method": "none",
                "alignment_hints": [],
                "parent_prompt_hash": parent["prompt_hash"],
            },
        )
        if base_trial.prompt_hash != parent["prompt_hash"]:
            raise ValueError(f"Baseline prompt changed for {record.verse_reference}")

        ibm_hints = ibm_aligner.hints(
            record.source,
            max_source_terms=int(config["max_source_terms"]),
            max_targets_per_term=int(config["max_targets_per_term"]),
            minimum_source_sentences=int(config["minimum_cooccurrences"]),
            minimum_target_sentences=int(config["minimum_cooccurrences"]),
            minimum_forward_probability=float(
                config["ibm_minimum_forward_probability"]
            ),
            minimum_reverse_probability=float(
                config["ibm_minimum_reverse_probability"]
            ),
            minimum_confidence=float(config["ibm_minimum_confidence"]),
            maximum_source_document_fraction=float(
                config["ibm_maximum_source_document_fraction"]
            ),
            reverse_rank=int(config["ibm_reverse_rank"]),
            ignored_source_tokens=ENGLISH_FUNCTION_WORDS,
        )
        subword_hints = subword_aligner.hints(
            record.source,
            max_source_terms=int(config["max_source_terms"]),
            max_targets_per_term=int(config["max_targets_per_term"]),
            minimum_cooccurrences=int(config["minimum_cooccurrences"]),
            minimum_source_coverage=float(config["minimum_source_coverage"]),
            minimum_target_precision=float(config["minimum_target_precision"]),
            minimum_confidence=float(config["minimum_confidence"]),
        )
        hints = _merge_hints(
            ibm_hints,
            subword_hints,
            minimum_subword_unigram_confidence=float(
                config["minimum_subword_unigram_confidence"]
            ),
            maximum=int(config["max_source_terms"]),
        )
        treatment_messages = _add_alignment_section(base_messages, hints)
        common_metadata = {
            **base_trial.metadata,
            "alignment_method": "hybrid_ibm1_contextual_subword_association",
            "alignment_training_pairs": len(context.approved_pool),
            "alignment_hints": [asdict(hint) for hint in hints],
            "alignment_training_indices_sha256": hashlib.sha256(
                json.dumps(
                    sorted(context.approved_pool), separators=(",", ":")
                ).encode("utf-8")
            ).hexdigest(),
        }
        treatment_trial = replace(
            base_trial,
            trial_id=f"alignment_hints|{unit.unit_id}",
            arm="alignment_hints",
            messages=treatment_messages,
            metadata=common_metadata,
        )
        trials.extend((base_trial, treatment_trial))

    if len(trials) != 10:
        raise ValueError(f"Expected ten paired calls; got {len(trials)}")
    return trials
