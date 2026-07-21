"""Fresh paired screen of source-only English passage context for Gata'."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.models import Message, TrialSpec
from ebiblebench.prompts import translation_messages
from ebiblebench.retrieval import BranchingBM25


MODEL_ID = "openai/gpt-5.6-luna"
FINAL_SOURCE_MARKER = "Translate this next source verse:\n"
CONTEXT_HEADING = "English passage context (do not translate these lines)"


def _load_checked(plan: dict, name: str):
    item = plan["frozen_inputs"][name]
    path = (Path(__file__).parent / item["file"]).resolve()
    if file_sha256(path) != item["sha256"]:
        raise ValueError(f"Frozen input changed: {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _insert_context(messages, context_lines: list[tuple[str, str]]):
    user = messages[1]
    if user.content.count(FINAL_SOURCE_MARKER) != 1:
        raise ValueError("Unexpected final-source prompt structure")
    before, final = user.content.split(FINAL_SOURCE_MARKER)
    rendered = "\n".join(f"[{reference}] {source}" for reference, source in context_lines)
    section = (
        f"{CONTEXT_HEADING}:\n{rendered}\n"
        "Use these neighboring English verses only to understand discourse, "
        "referents, and meaning. Translate only the final source verse below, "
        "and do not add information that is absent from that final verse."
    )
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
    selection = _load_checked(plan, "selection_manifest")
    rows_by_index = {row["target_index"]: row for row in selection["rows"]}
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
        selected = rows_by_index[unit.target_index]
        context_indices = selected["context_indices"]
        context_lines = [
            (
                context.corpus.verse_references[index],
                context.corpus.source_lines[index].strip(),
            )
            for index in context_indices
        ]
        examples = retriever.search_by_index(
            unit.target_index,
            int(retrieval["examples"]),
            allowed_indices=context.approved_pool,
        )
        messages = translation_messages(
            corpus=context.corpus,
            target_index=unit.target_index,
            examples=examples,
            source_language="English",
            target_language="Gata' (ISO gaq, Odia script)",
        )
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
            "example_indices": [row.index for row in examples],
            "retrieved_example_count": 20,
            "fresh_outcome_blind_unit": True,
            "source_context_indices": context_indices,
            "source_context": [
                {"verse_reference": reference, "source_text": source}
                for reference, source in context_lines
            ],
        }
        baseline = TrialSpec(
            trial_id=f"gold_20|{unit.unit_id}",
            unit_id=unit.unit_id,
            arm="gold_20",
            model=MODEL_ID,
            messages=messages,
            source_text=record.source,
            reference_text=record.target,
            line_number=record.line_number,
            temperature=None,
            max_tokens=int(execution["max_tokens"]),
            reasoning_effort="none",
            metadata={**common, "passage_aid": "none"},
        )
        trials.extend(
            [
                baseline,
                replace(
                    baseline,
                    trial_id=f"source_window_3|{unit.unit_id}",
                    arm="source_window_3",
                    messages=_insert_context(messages, context_lines),
                    metadata={
                        **common,
                        "passage_aid": "three_previous_and_three_following_english_verses",
                    },
                ),
            ]
        )
    if len(trials) != 24:
        raise ValueError(f"Expected twenty-four paired calls; got {len(trials)}")
    return trials
