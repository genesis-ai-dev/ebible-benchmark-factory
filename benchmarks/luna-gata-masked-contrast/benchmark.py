"""Paired Gata' screen of source-only masked contrast retrieval."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, replace
from pathlib import Path

from ebiblebench.contrastive import DEFAULT_BOUNDARY_STOPWORDS, MaskedContrastRetriever
from ebiblebench.corpus import file_sha256
from ebiblebench.models import Message, TrialSpec
from ebiblebench.prompts import translation_messages
from ebiblebench.retrieval import BranchingBM25


MODEL_ID = "openai/gpt-5.6-luna"
FINAL_SOURCE_MARKER = "Translate this next source verse:\n"
IGNORED_UNIGRAMS = frozenset(
    """
    a about above after again against all am an and any are as at be because
    been before being below between both but by can cannot could did do does
    doing down during each few for from further had has have having he her here
    hers herself him himself his how i if in into is it its itself just let may
    me more most must my myself no nor not of off on once only or other ought
    our ours ourselves out over own same she should so some still such than that
    the their theirs them themselves then there these they this those through to
    too under until up us very was we were what when where which while who whom
    whose why will with would you your yours yourself yourselves yet also
    """.split()
)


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


def _render_contrasts(evidence) -> str:
    lines = [
        "Masked contrast evidence from approved gold translations:",
        "For each pair, the focus phrase was removed before matching source "
        "contexts. The WITH row contains the focus; the nearby WITHOUT row does "
        "not. Infer cautiously which target-language difference may realize the "
        "focus. Use the complete translations as evidence, adapt grammar and "
        "inflection, and do not copy unrelated details. Translate only the final "
        "source verse.",
    ]
    for number, row in enumerate(evidence, 1):
        lines.extend(
            [
                "",
                f"Contrast {number} — focus: {row.focus}",
                "WITH focus:",
                f"Source: {_highlight(row.positive_source, row.focus)}",
                f"Translation: {row.positive_target}",
                "MATCHED WITHOUT focus:",
                f"Source: {row.negative_source}",
                f"Translation: {row.negative_target}",
            ]
        )
    return "\n".join(lines)


def _insert_contrasts(messages, evidence):
    user = messages[1]
    if user.content.count(FINAL_SOURCE_MARKER) != 1:
        raise ValueError("Unexpected final-source prompt structure")
    before, final = user.content.split(FINAL_SOURCE_MARKER)
    section = _render_contrasts(evidence)
    return messages[0], Message(
        "user", f"{before}{section}\n\n{FINAL_SOURCE_MARKER}{final}"
    )


def build_trials(context):
    plan = context.plan.data
    execution = plan["execution"]
    if execution["model"] != MODEL_ID or execution.get("reasoning_effort") != "none":
        raise ValueError("Screen requires exact Luna with reasoning disabled")
    if execution.get("temperature") is not None:
        raise ValueError("Temperature must be omitted")
    if len(context.units) != 10 or len(context.approved_pool) != 600:
        raise ValueError("Screen requires ten gated units and 600 approved pairs")

    frozen_manifest = _load_checked(plan, "evidence_manifest")
    expected = {int(row["target_index"]): row for row in frozen_manifest["rows"]}
    rows = [
        (index, context.corpus.source_lines[index], context.corpus.target_lines[index])
        for index in sorted(context.approved_pool)
    ]
    config = plan["masked_contrast"]
    miner = MaskedContrastRetriever(
        rows,
        maximum_phrase_words=int(config["maximum_phrase_words"]),
        ignored_unigrams=IGNORED_UNIGRAMS,
        boundary_stopwords=DEFAULT_BOUNDARY_STOPWORDS,
    )
    retrieval = plan["retrieval"]
    retriever = BranchingBM25(
        context.corpus,
        coverage_weight=float(retrieval["coverage_weight"]),
        max_restarts=int(retrieval["max_restarts"]),
    )
    pool_hash = hashlib.sha256(
        json.dumps(sorted(context.approved_pool), separators=(",", ":")).encode()
    ).hexdigest()
    trials = []
    for unit in context.units:
        record = context.corpus.record(unit.target_index)
        full = retriever.search_by_index(
            unit.target_index,
            int(retrieval["equal_count_control_examples"]),
            allowed_indices=context.approved_pool,
        )
        baseline_count = int(retrieval["baseline_examples"])
        base_examples = full[:baseline_count]
        evidence = miner.evidence(
            record.source,
            baseline_indices={row.index for row in base_examples},
            maximum_pairs=int(config["pairs"]),
            minimum_document_frequency=int(config["minimum_document_frequency"]),
            maximum_document_fraction=float(config["maximum_document_fraction"]),
            maximum_baseline_coverage=int(config["maximum_baseline_coverage"]),
            minimum_score=float(config["minimum_score"]),
        )
        if len(full) != 26 or len(evidence) != 3:
            raise ValueError(f"Frozen evidence cardinality changed for {record.verse_reference}")
        observed = [
            {
                "focus": row.focus,
                "positive_index": row.positive_index,
                "negative_index": row.negative_index,
                "baseline_coverage": row.baseline_coverage,
                "source_document_frequency": row.source_document_frequency,
                "query_positive_similarity": row.query_positive_similarity,
                "positive_negative_similarity": row.positive_negative_similarity,
                "score": row.score,
            }
            for row in evidence
        ]
        expected_row = expected[unit.target_index]
        if [row.index for row in base_examples] != expected_row["baseline_indices"]:
            raise ValueError(f"Baseline retrieval changed for {record.verse_reference}")
        if observed != expected_row["evidence"]:
            raise ValueError(f"Masked contrast evidence changed for {record.verse_reference}")

        base_messages = translation_messages(
            corpus=context.corpus,
            target_index=unit.target_index,
            examples=base_examples,
            source_language="English",
            target_language="Gata' (ISO gaq, Odia script)",
        )
        control_messages = translation_messages(
            corpus=context.corpus,
            target_index=unit.target_index,
            examples=full,
            source_language="English",
            target_language="Gata' (ISO gaq, Odia script)",
        )
        evidence_indices = [
            index
            for row in evidence
            for index in (row.positive_index, row.negative_index)
        ]
        common = {
            "target_index": unit.target_index,
            "verse_reference": record.verse_reference,
            "language_code": "gaq",
            "language_name": "Gata'",
            "language_family": "Austroasiatic",
            "target_script": "Odia",
            "resource_tier": "sparse",
            "retrieval_strategy": "branching",
            "approved_pool_sha256": pool_hash,
        }
        base = TrialSpec(
            trial_id=f"gold_20|{unit.unit_id}",
            unit_id=unit.unit_id,
            arm="gold_20",
            model=MODEL_ID,
            messages=base_messages,
            source_text=record.source,
            reference_text=record.target,
            line_number=record.line_number,
            temperature=None,
            max_tokens=int(execution["max_tokens"]),
            reasoning_effort="none",
            metadata={
                **common,
                "example_indices": [row.index for row in base_examples],
                "retrieved_example_count": 20,
                "parallel_context_rows": 20,
                "aid": "none",
            },
        )
        trials.extend(
            [
                base,
                replace(
                    base,
                    trial_id=f"gold_26|{unit.unit_id}",
                    arm="gold_26",
                    messages=control_messages,
                    metadata={
                        **common,
                        "example_indices": [row.index for row in full],
                        "retrieved_example_count": 26,
                        "parallel_context_rows": 26,
                        "aid": "six_additional_ordinary_gold_examples",
                    },
                ),
                replace(
                    base,
                    trial_id=f"masked_contrast|{unit.unit_id}",
                    arm="masked_contrast",
                    messages=_insert_contrasts(base_messages, evidence),
                    metadata={
                        **common,
                        "example_indices": [row.index for row in base_examples]
                        + evidence_indices,
                        "retrieved_example_count": 20,
                        "contrast_pair_count": 3,
                        "parallel_context_rows": 26,
                        "aid": "three_source_only_masked_with_without_pairs",
                        "masked_contrast_evidence": [asdict(row) for row in evidence],
                        "selection_uses_target_text": False,
                    },
                ),
            ]
        )
    if len(trials) != 30:
        raise ValueError(f"Expected thirty paired calls; got {len(trials)}")
    return trials
