"""Fresh paired confirmation of source-coverage-gated structured aids."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from ebiblebench.alignment import IBM1LexicalAligner, LexicalHint, SubwordAssociationAligner, lexical_tokens
from ebiblebench.contextual_lexicon import MaskedContextConcordancer, ParallelEvidence
from ebiblebench.corpus import file_sha256
from ebiblebench.models import Message, TrialSpec
from ebiblebench.prompts import translation_messages
from ebiblebench.retrieval import BranchingBM25


MODEL_ID = "openai/gpt-5.6-luna"
FINAL_SOURCE_MARKER = "Translate this next source verse:\n"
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


def _load_json_checked(relative: str, expected_hash: str):
    path = (Path(__file__).parent / relative).resolve()
    if file_sha256(path) != expected_hash:
        raise ValueError(f"Frozen input changed: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _coverage_gaps(source: str, example_sources: list[str]) -> tuple[str, ...]:
    counts: Counter[str] = Counter(
        token
        for example in example_sources
        for token in set(lexical_tokens(example))
    )
    content = dict.fromkeys(
        token
        for token in lexical_tokens(source)
        if token not in ENGLISH_FUNCTION_WORDS
    )
    return tuple(token for token in content if counts[token] == 0)


def _hmm_supported(
    evidence: ParallelEvidence,
    source_terms: dict,
    minimum_count: int,
) -> bool:
    focus_tokens = [
        token
        for token in lexical_tokens(evidence.focus)
        if token not in ENGLISH_FUNCTION_WORDS
    ]
    for source_token in focus_tokens:
        alignments = source_terms.get(source_token, {}).get(
            "target_alignment_counts", {}
        )
        for aligned_target, count in alignments.items():
            if int(count) < minimum_count:
                continue
            if any(
                form in aligned_target or aligned_target in form
                for form in evidence.attested_target_forms
            ):
                return True
    return False


def _merge_hints(
    ibm_hints: tuple[LexicalHint, ...],
    subword_hints: tuple[LexicalHint, ...],
    *,
    minimum_subword_unigram_confidence: float,
    maximum: int,
) -> tuple[LexicalHint, ...]:
    contextual = [hint for hint in subword_hints if len(hint.source.split()) > 1]
    contextual.sort(key=lambda hint: (-len(hint.source.split()), -hint.confidence, hint.source))
    strong_unigrams = [
        hint
        for hint in subword_hints
        if len(hint.source.split()) == 1
        and hint.confidence >= minimum_subword_unigram_confidence
    ]
    strong_unigrams.sort(key=lambda hint: (-hint.confidence, hint.source))
    merged: list[LexicalHint] = []
    used_sources: set[str] = set()
    used_targets: set[str] = set()
    for hint in [*contextual, *ibm_hints, *strong_unigrams]:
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


def _all_hints(source, ibm, subword, config) -> tuple[LexicalHint, ...]:
    ibm_hints = ibm.hints(
        source,
        max_source_terms=int(config["max_source_terms"]),
        max_targets_per_term=int(config["max_targets_per_term"]),
        minimum_source_sentences=int(config["minimum_cooccurrences"]),
        minimum_target_sentences=int(config["minimum_cooccurrences"]),
        minimum_forward_probability=float(config["ibm_minimum_forward_probability"]),
        minimum_reverse_probability=float(config["ibm_minimum_reverse_probability"]),
        minimum_confidence=float(config["ibm_minimum_confidence"]),
        maximum_source_document_fraction=float(config["ibm_maximum_source_document_fraction"]),
        reverse_rank=int(config["ibm_reverse_rank"]),
        ignored_source_tokens=ENGLISH_FUNCTION_WORDS,
    )
    subword_hints = subword.hints(
        source,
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
        minimum_subword_unigram_confidence=float(config["minimum_subword_unigram_confidence"]),
        maximum=int(config["max_source_terms"]),
    )


def _render_aid(
    gaps: tuple[str, ...],
    scaffold: str,
    evidence: tuple[ParallelEvidence, ...],
) -> str:
    lines = [
        "Coverage-gated source aid:",
        "The 20 approved examples above contain no exact English occurrence for "
        f"these content terms: {', '.join(gaps)}.",
        "",
        "Source-only explicit meaning scaffold:",
        scaffold,
        "Use the scaffold only to clarify the final source; do not translate it as "
        "an additional sentence.",
    ]
    if evidence:
        lines.extend(
            [
                "",
                "High-confidence companion-term evidence:",
                "The presence of a retrieval gap activates this verse-level aid. "
                "Each row below supports another query term from the approved "
                "corpus and was selected after masking its focus expression. "
                "Treat it as fallible contextual evidence and inflect forms as "
                "required.",
            ]
        )
        for number, row in enumerate(evidence, 1):
            forms = ", ".join(f"*{form}*" for form in row.attested_target_forms)
            lines.extend(
                [
                    "",
                    f"Gap evidence {number} — English focus: {row.focus}",
                    f"Approved source: {row.source}",
                    f"Approved translation: {row.target}",
                    f"Automatically aligned complete target form(s): {forms}",
                ]
            )
    return "\n".join(lines)


def _insert_aid(messages: tuple[Message, Message], aid: str) -> tuple[Message, Message]:
    user = messages[1]
    if user.content.count(FINAL_SOURCE_MARKER) != 1:
        raise ValueError("Unexpected final-source structure")
    before, final = user.content.split(FINAL_SOURCE_MARKER)
    return messages[0], Message(
        "user", f"{before}{aid}\n\n{FINAL_SOURCE_MARKER}{final}"
    )


def build_trials(context):
    plan = context.plan.data
    execution = plan["execution"]
    if execution["model"] != MODEL_ID or execution.get("reasoning_effort") != "none":
        raise ValueError("Confirmation requires exact Luna with reasoning disabled")
    if execution.get("temperature") is not None:
        raise ValueError("Temperature must be omitted")
    if len(context.units) != 10 or len(context.approved_pool) != 600:
        raise ValueError("Confirmation requires ten fresh units and 600 approved pairs")

    frozen = plan["frozen_inputs"]
    selection = _load_json_checked(frozen["selection_file"], frozen["selection_sha256"])
    expected_gaps = {
        int(row["target_index"]): tuple(row["coverage_gaps"])
        for row in selection["rows"]
    }
    scaffold_payload = _load_json_checked(frozen["scaffold_file"], frozen["scaffold_sha256"])
    scaffolds = {
        int(row["target_index"]): str(row["scaffold"])
        for row in scaffold_payload["rows"]
    }
    hmm_payload = _load_json_checked(
        frozen["hmm_support_file"], frozen["hmm_support_sha256"]
    )
    if hmm_payload.get("method") != "eflomal_model_3_forward_reverse_intersection":
        raise ValueError("Unexpected HMM support method")
    hmm_terms = hmm_payload["source_terms"]
    hmm_minimum = int(hmm_payload["minimum_agreement_count_for_prompt"])
    expected_units = {unit.target_index for unit in context.units}
    if set(expected_gaps) != expected_units or set(scaffolds) != expected_units:
        raise ValueError("Frozen selection, scaffolds, and evaluation units differ")

    retrieval = plan["retrieval"]
    retriever = BranchingBM25(
        context.corpus,
        coverage_weight=float(retrieval["coverage_weight"]),
        max_restarts=int(retrieval["max_restarts"]),
    )
    rows = [
        (index, context.corpus.source_lines[index], context.corpus.target_lines[index])
        for index in sorted(context.approved_pool)
    ]
    bitext = [(source, target) for _, source, target in rows]
    config = plan["contextual_concordance"]
    ibm = IBM1LexicalAligner.fit(bitext, iterations=int(config["ibm_iterations"]))
    subword = SubwordAssociationAligner.fit(
        bitext,
        maximum_source_words=int(config["maximum_source_words"]),
        minimum_target_characters=int(config["minimum_target_characters"]),
        maximum_target_characters=int(config["maximum_target_characters"]),
        ignored_source_tokens=ENGLISH_FUNCTION_WORDS,
        blocked_source_boundary_tokens=ENGLISH_COORDINATORS,
    )
    concordancer = MaskedContextConcordancer(rows)

    trials = []
    for unit in context.units:
        record = context.corpus.record(unit.target_index)
        examples = retriever.search_by_index(
            unit.target_index,
            int(retrieval["examples"]),
            allowed_indices=context.approved_pool,
        )
        if len(examples) != 20:
            raise ValueError(f"Expected 20 examples for {record.verse_reference}")
        gaps = _coverage_gaps(record.source, [example.source for example in examples])
        if gaps != expected_gaps[unit.target_index] or not gaps:
            raise ValueError(
                f"Coverage gaps changed for {record.verse_reference}: {gaps}"
            )
        messages = translation_messages(
            corpus=context.corpus,
            target_index=unit.target_index,
            examples=examples,
            source_language="English",
            target_language="Usarufa (ISO usa, Latin script)",
        )
        all_hints = _all_hints(record.source, ibm, subword, config)
        unfiltered_evidence = concordancer.evidence(
            record.source,
            all_hints,
            max_focuses=int(config["max_source_terms"]),
            max_forms=int(config["maximum_forms_per_focus"]),
            minimum_similarity=float(config["minimum_masked_similarity"]),
        )
        evidence = tuple(
            row
            for row in unfiltered_evidence
            if _hmm_supported(row, hmm_terms, hmm_minimum)
        )[: int(config["maximum_focuses"])]
        common = {
            "target_index": unit.target_index,
            "verse_reference": record.verse_reference,
            "example_indices": [example.index for example in examples],
            "retrieved_example_count": len(examples),
            "retrieval_strategy": "branching",
            "language_code": "usa",
            "language_name": "Usarufa",
            "coverage_gaps": gaps,
            "gap_count": len(gaps),
            "alignment_hints": [asdict(hint) for hint in all_hints],
            "pre_hmm_concordance_evidence": [
                asdict(row) for row in unfiltered_evidence
            ],
            "concordance_evidence": [asdict(row) for row in evidence],
            "alignment_agreement_filter": (
                "hybrid_candidate_and_eflomal_model3_bidirectional_intersection"
            ),
            "approved_pool_sha256": hashlib.sha256(
                json.dumps(sorted(context.approved_pool), separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
        }
        base = TrialSpec(
            trial_id=f"baseline|{unit.unit_id}",
            unit_id=unit.unit_id,
            arm="baseline",
            model=MODEL_ID,
            messages=messages,
            source_text=record.source,
            reference_text=record.target,
            line_number=record.line_number,
            temperature=None,
            max_tokens=int(execution["max_tokens"]),
            reasoning_effort="none",
            metadata={**common, "aid": "none"},
        )
        aid = _render_aid(gaps, scaffolds[unit.target_index], evidence)
        trials.extend(
            [
                base,
                replace(
                    base,
                    trial_id=f"coverage_gated_aid|{unit.unit_id}",
                    arm="coverage_gated_aid",
                    messages=_insert_aid(messages, aid),
                    metadata={
                        **common,
                        "aid": "verse_coverage_gated_scaffold_and_concordance",
                        "semantic_scaffold": scaffolds[unit.target_index],
                    },
                ),
            ]
        )
    if len(trials) != 20:
        raise ValueError(f"Expected twenty paired calls; got {len(trials)}")
    return trials
