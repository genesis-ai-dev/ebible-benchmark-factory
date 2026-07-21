"""Paired Luna test of a compact, machine-attested contrast glossary."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import replace
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.models import Message, TrialSpec
from ebiblebench.prompts import translation_messages
from ebiblebench.retrieval import BranchingBM25


MODEL_ID = "openai/gpt-5.6-luna"
FINAL_SOURCE_MARKER = "Translate this next source verse:\n"
GLOSSARY_HEADING = "Corpus-induced terminology suggestions:"


def _load_checked(plan: dict, name: str):
    item = plan["frozen_inputs"][name]
    path = (Path(__file__).parent / item["file"]).resolve()
    if file_sha256(path) != item["sha256"]:
        raise ValueError(f"Frozen input changed: {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _render_glossary(entries: list[dict]) -> str:
    accepted = [entry for entry in entries if entry["accepted_form"] is not None]
    lines = [
        GLOSSARY_HEADING,
        "These are fallible corpus-derived hints, not mandatory substitutions. "
        "Each Gata' span was copied exactly from an approved translation where "
        "the English focus occurred and was absent from a matched comparison. "
        "Use a hint only when its sense fits the final source; adapt grammar or "
        "ignore it when needed.",
    ]
    for entry in accepted:
        lines.append(
            f"- English focus `{entry['focus']}` -> attested Gata' `{entry['accepted_form']}`"
        )
    return "\n".join(lines)


def _insert_glossary(messages, entries: list[dict]):
    user = messages[1]
    if user.content.count(FINAL_SOURCE_MARKER) != 1:
        raise ValueError("Unexpected final-source prompt structure")
    before, final = user.content.split(FINAL_SOURCE_MARKER)
    section = _render_glossary(entries)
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
    artifact = _load_checked(plan, "attested_glossary")
    evidence_manifest = _load_checked(plan, "evidence_manifest")
    glossary_rows = {int(row["target_index"]): row for row in artifact["rows"]}
    evidence_rows = {
        int(row["target_index"]): row for row in evidence_manifest["rows"]
    }
    expected_units = {unit.target_index for unit in context.units}
    if len(context.units) != 10 or set(glossary_rows) != expected_units:
        raise ValueError("Glossary artifact and evaluation units differ")
    if set(evidence_rows) != expected_units or artifact["counts"]["accepted"] != 28:
        raise ValueError("Frozen evidence or accepted-entry count changed")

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
        examples = retriever.search_by_index(
            unit.target_index,
            int(retrieval["examples"]),
            allowed_indices=context.approved_pool,
        )
        expected_indices = evidence_rows[unit.target_index]["baseline_indices"]
        if [row.index for row in examples] != expected_indices:
            raise ValueError(f"Frozen 20-example retrieval changed: {unit.unit_id}")
        entries = glossary_rows[unit.target_index]["entries"]
        for entry in entries:
            form = entry["accepted_form"]
            if form is None:
                continue
            positive = unicodedata.normalize(
                "NFC", context.corpus.target_lines[int(entry["positive_index"])]
            )
            negative = unicodedata.normalize(
                "NFC", context.corpus.target_lines[int(entry["negative_index"])]
            )
            if form not in positive or form in negative:
                raise ValueError(f"Attestation changed: {unit.unit_id}")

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
            "posthoc_development": True,
        }
        baseline = TrialSpec(
            trial_id=f"gold_20_fresh|{unit.unit_id}",
            unit_id=unit.unit_id,
            arm="gold_20_fresh",
            model=MODEL_ID,
            messages=messages,
            source_text=record.source,
            reference_text=record.target,
            line_number=record.line_number,
            temperature=None,
            max_tokens=int(execution["max_tokens"]),
            reasoning_effort="none",
            metadata={**common, "aid": "none", "glossary_entry_count": 0},
        )
        accepted_entries = [
            entry for entry in entries if entry["accepted_form"] is not None
        ]
        trials.extend(
            [
                baseline,
                replace(
                    baseline,
                    trial_id=f"attested_glossary|{unit.unit_id}",
                    arm="attested_glossary",
                    messages=_insert_glossary(messages, entries),
                    metadata={
                        **common,
                        "aid": "compact_machine_attested_contrast_glossary",
                        "glossary_entry_count": len(accepted_entries),
                        "glossary_entries": accepted_entries,
                        "artifact_sha256": plan["frozen_inputs"][
                            "attested_glossary"
                        ]["sha256"],
                    },
                ),
            ]
        )
    if len(trials) != 20:
        raise ValueError(f"Expected twenty paired calls; got {len(trials)}")
    return trials
