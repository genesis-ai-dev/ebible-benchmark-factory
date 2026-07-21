"""Paired Usarufa pilot for contextual concordances and semantic scaffolds."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

from ebiblebench.alignment import IBM1LexicalAligner, LexicalHint, SubwordAssociationAligner
from ebiblebench.contextual_lexicon import MaskedContextConcordancer, ParallelEvidence
from ebiblebench.corpus import file_sha256
from ebiblebench.models import Message, TrialSpec


MODEL_ID = "openai/gpt-5.6-luna"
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
FINAL_SOURCE_MARKER = "Translate this next source verse:\n"


def _load_parent_rows(plan: dict) -> dict[int, dict]:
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


def _load_scaffolds(plan: dict) -> dict[int, str]:
    config = plan["semantic_scaffold"]
    path = (Path(__file__).parent / config["file"]).resolve()
    if file_sha256(path) != config["sha256"]:
        raise ValueError("Frozen semantic scaffold file changed")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("model") != config["generation_model"]:
        raise ValueError("Unexpected semantic scaffold generation model")
    rows = payload.get("rows", [])
    if any(row.get("reasoning_tokens") for row in rows):
        raise ValueError("Semantic scaffold generation used reasoning tokens")
    return {int(row["target_index"]): str(row["scaffold"]) for row in rows}


def _merge_hints(
    ibm_hints: tuple[LexicalHint, ...],
    subword_hints: tuple[LexicalHint, ...],
    *,
    minimum_subword_unigram_confidence: float,
    maximum: int,
) -> tuple[LexicalHint, ...]:
    contextual_subwords = [hint for hint in subword_hints if len(hint.source.split()) > 1]
    contextual_subwords.sort(
        key=lambda hint: (-len(hint.source.split()), -hint.confidence, hint.source)
    )
    strong_unigrams = [
        hint
        for hint in subword_hints
        if len(hint.source.split()) == 1
        and hint.confidence >= minimum_subword_unigram_confidence
    ]
    strong_unigrams.sort(key=lambda hint: (-hint.confidence, hint.source))
    merged: list[LexicalHint] = []
    used_targets: set[str] = set()
    used_sources: set[str] = set()
    for hint in [*contextual_subwords, *ibm_hints, *strong_unigrams]:
        if hint.source in used_sources:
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
            for existing in used_targets
        ):
            continue
        merged.append(hint)
        used_sources.add(hint.source)
        used_targets.update(hint.targets)
        if len(merged) == maximum:
            break
    merged.sort(key=lambda hint: (-hint.confidence, hint.source))
    return tuple(merged)


def _insert_aid(messages: tuple[Message, Message], aid: str) -> tuple[Message, Message]:
    user = messages[1]
    if user.content.count(FINAL_SOURCE_MARKER) != 1:
        raise ValueError("Stored prompt has an unexpected final-source structure")
    before, final = user.content.split(FINAL_SOURCE_MARKER)
    content = f"{before}{aid.strip()}\n\n{FINAL_SOURCE_MARKER}{final}"
    return messages[0], Message("user", content)


def _render_concordance(evidence: tuple[ParallelEvidence, ...]) -> str:
    lines = [
        "Contextual lexical concordance from approved parallel text:",
        "Each row was selected after masking the focus phrase and matching the "
        "remaining English context. Treat it as fallible evidence. Translate only "
        "the final source verse below.",
    ]
    for number, row in enumerate(evidence, 1):
        forms = ", ".join(f"*{form}*" for form in row.attested_target_forms)
        lines.extend(
            [
                "",
                f"Concordance {number} — English focus: {row.focus}",
                f"Approved source: {row.source}",
                f"Approved translation: {row.target}",
                f"Automatically aligned complete target form(s): {forms}",
            ]
        )
    return "\n".join(lines)


def _render_scaffold(scaffold: str) -> str:
    return (
        "Source-only semantic scaffold (English meaning aid):\n"
        f"{scaffold}\n"
        "Use this only to disambiguate the final source. Translate the final source "
        "once; do not translate the scaffold as an additional sentence."
    )


def _alignment_hints(record, ibm_aligner, subword_aligner, config) -> tuple[LexicalHint, ...]:
    ibm_hints = ibm_aligner.hints(
        record.source,
        max_source_terms=int(config["max_source_terms"]),
        max_targets_per_term=int(config["max_targets_per_term"]),
        minimum_source_sentences=int(config["minimum_cooccurrences"]),
        minimum_target_sentences=int(config["minimum_cooccurrences"]),
        minimum_forward_probability=float(config["ibm_minimum_forward_probability"]),
        minimum_reverse_probability=float(config["ibm_minimum_reverse_probability"]),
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
    return _merge_hints(
        ibm_hints,
        subword_hints,
        minimum_subword_unigram_confidence=float(
            config["minimum_subword_unigram_confidence"]
        ),
        maximum=int(config["max_source_terms"]),
    )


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

    parent_rows = _load_parent_rows(plan)
    scaffolds = _load_scaffolds(plan)
    if set(scaffolds) != {unit.target_index for unit in context.units}:
        raise ValueError("Frozen scaffolds do not exactly match evaluation units")

    alignment = plan["contextual_concordance"]
    rows = [
        (
            index,
            context.corpus.source_lines[index],
            context.corpus.target_lines[index],
        )
        for index in sorted(context.approved_pool)
    ]
    bitext = [(source, target) for _, source, target in rows]
    ibm_aligner = IBM1LexicalAligner.fit(
        bitext, iterations=int(alignment["ibm_iterations"])
    )
    subword_aligner = SubwordAssociationAligner.fit(
        bitext,
        maximum_source_words=int(alignment["maximum_source_words"]),
        minimum_target_characters=int(alignment["minimum_target_characters"]),
        maximum_target_characters=int(alignment["maximum_target_characters"]),
        ignored_source_tokens=ENGLISH_FUNCTION_WORDS,
        blocked_source_boundary_tokens=ENGLISH_COORDINATORS,
    )
    concordancer = MaskedContextConcordancer(rows)
    pool_hash = hashlib.sha256(
        json.dumps(sorted(context.approved_pool), separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    trials = []
    for unit in context.units:
        record = context.corpus.record(unit.target_index)
        parent = parent_rows[unit.target_index]
        example_indices = [int(index) for index in parent["metadata"]["example_indices"]]
        if len(example_indices) != int(plan["retrieval"]["examples"]):
            raise ValueError(f"Stored example count changed for {record.verse_reference}")
        if not set(example_indices).issubset(context.approved_pool):
            raise ValueError("Stored example is outside the approved pool")
        base_messages = tuple(
            Message(str(message["role"]), str(message["content"]))
            for message in parent["messages"]
        )
        base = TrialSpec(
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
                "aid": "none",
                "parent_prompt_hash": parent["prompt_hash"],
            },
        )
        if base.prompt_hash != parent["prompt_hash"]:
            raise ValueError(f"Baseline prompt changed for {record.verse_reference}")

        hints = _alignment_hints(record, ibm_aligner, subword_aligner, alignment)
        evidence = concordancer.evidence(
            record.source,
            hints,
            max_focuses=int(alignment["maximum_focuses"]),
            max_forms=int(alignment["maximum_forms_per_focus"]),
            minimum_similarity=float(alignment["minimum_masked_similarity"]),
        )
        concordance = _render_concordance(evidence) if evidence else ""
        scaffold = _render_scaffold(scaffolds[unit.target_index])
        evidence_metadata = [asdict(row) for row in evidence]
        common = {
            **base.metadata,
            "alignment_training_pairs": len(rows),
            "alignment_training_indices_sha256": pool_hash,
            "alignment_hints": [asdict(hint) for hint in hints],
            "concordance_evidence": evidence_metadata,
        }
        concordance_messages = (
            _insert_aid(base_messages, concordance) if concordance else base_messages
        )
        trials.extend(
            [
                base,
                replace(
                    base,
                    trial_id=f"contextual_concordance|{unit.unit_id}",
                    arm="contextual_concordance",
                    messages=concordance_messages,
                    metadata={**common, "aid": "contextual_concordance"},
                ),
                replace(
                    base,
                    trial_id=f"semantic_scaffold|{unit.unit_id}",
                    arm="semantic_scaffold",
                    messages=_insert_aid(base_messages, scaffold),
                    metadata={
                        **common,
                        "aid": "semantic_scaffold",
                        "semantic_scaffold": scaffolds[unit.target_index],
                    },
                ),
                replace(
                    base,
                    trial_id=f"combined|{unit.unit_id}",
                    arm="combined",
                    messages=_insert_aid(
                        base_messages,
                        f"{concordance}\n\n{scaffold}" if concordance else scaffold,
                    ),
                    metadata={
                        **common,
                        "aid": "contextual_concordance_plus_semantic_scaffold",
                        "semantic_scaffold": scaffolds[unit.target_index],
                    },
                ),
            ]
        )

    if len(trials) != 20:
        raise ValueError(f"Expected twenty paired calls; got {len(trials)}")
    return trials
