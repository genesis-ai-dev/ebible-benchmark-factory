"""Eight independent exact-prompt Luna draws for an oracle Best-of-N screen."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from ebiblebench.corpus import CorpusPair, file_sha256
from ebiblebench.models import TrialSpec
from ebiblebench.prompts import translation_messages
from ebiblebench.retrieval import BranchingBM25

MODEL_ID = "openai/gpt-5.6-luna"
CANDIDATES = 8


def _load_panel(context):
    plan = context.plan.data
    panel = list(plan["language_panel"])
    configured = {
        str(Path(path).expanduser().resolve())
        for path in plan["corpus"]["target_files"]
    }
    panel_targets = {
        str(Path(language["target_file"]).expanduser().resolve())
        for language in panel
    }
    if configured != panel_targets:
        raise ValueError("corpus.target_files and language_panel targets must match")

    source = context.plan.corpus_path("source_file")
    references = context.plan.corpus_path("verse_reference_file")
    assert source is not None and references is not None
    required = set(context.approved_pool) | {unit.target_index for unit in context.units}
    loaded = []
    for language in panel:
        target = Path(language["target_file"]).expanduser().resolve()
        corpus = CorpusPair.load(source, target, references)
        missing = sorted(required.difference(corpus.valid_index_set))
        if missing:
            raise ValueError(f"{language['code']} is missing frozen indices: {missing[:5]}")
        loaded.append((language, corpus, file_sha256(target)))
    return loaded


def build_trials(context):
    plan = context.plan.data
    execution = plan["execution"]
    if execution["model"] != MODEL_ID or execution.get("reasoning_effort") != "none":
        raise ValueError("Screen requires exact Luna with reasoning disabled")
    if execution.get("temperature") is not None:
        raise ValueError("Temperature must be omitted")
    if len(context.units) != 5 or len(context.approved_pool) != 600:
        raise ValueError("Screen requires five shared verses and 600 approved pairs")

    languages = _load_panel(context)
    if len(languages) != 8:
        raise ValueError("Screen requires the frozen eight-language sparse panel")

    retrieval = plan["retrieval"]
    retriever = BranchingBM25(
        context.corpus,
        coverage_weight=float(retrieval["coverage_weight"]),
        max_restarts=int(retrieval["max_restarts"]),
    )
    templates_by_index = {}
    for unit in context.units:
        templates = retriever.search_by_index(
            unit.target_index,
            int(retrieval["max_examples"]),
            allowed_indices=context.approved_pool,
        )
        if len(templates) != 20:
            raise ValueError(f"Expected 20 examples for {unit.unit_id}")
        templates_by_index[unit.target_index] = templates

    trials = []
    for verse_slot, unit in enumerate(context.units, start=1):
        templates = templates_by_index[unit.target_index]
        example_indices = [example.index for example in templates]
        prefix_hash = hashlib.sha256(
            json.dumps(example_indices, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        for language_number, (language, corpus, target_sha256) in enumerate(
            languages, start=1
        ):
            code = str(language["code"])
            record = corpus.record(unit.target_index)
            localized = [
                replace(example, target=corpus.target_lines[example.index].strip())
                for example in templates
            ]
            max_tokens = int(
                execution["max_tokens"]
                if language["script"] == "Latin"
                else execution["non_latin_max_tokens"]
            )
            messages = translation_messages(
                corpus=corpus,
                target_index=unit.target_index,
                examples=localized,
                source_language="English",
                target_language=(
                    f"{language['name']} (ISO {code}, {language['script']} script)"
                ),
            )
            unit_id = (
                f"verse-{verse_slot:02d}-lang-{language_number:02d}-{code}-"
                f"line-{record.line_number:05d}"
            )
            common = {
                "target_index": unit.target_index,
                "verse_reference": record.verse_reference,
                "example_indices": example_indices,
                "history_indices": [],
                "history_mode": "none",
                "retrieval_strategy": "branching",
                "retrieved_example_count": 20,
                "retrieval_prefix_sha256": prefix_hash,
                "example_target_quality": "approved gold corpus reference",
                "shared_verse_slot": verse_slot,
                "language_panel_index": language_number,
                "language_code": code,
                "language_name": language["name"],
                "language_family": language["family"],
                "language_macroarea": language["macroarea"],
                "target_script": language["script"],
                "target_file": str(corpus.target_path),
                "target_sha256": target_sha256,
                "resource_tier": language["resource_tier"],
                "candidate_generation": "eight_independent_exact_prompt_draws",
                "selection_method": "offline_gold_chrf_oracle",
                "gold_used_for_generation": False,
            }
            first = TrialSpec(
                trial_id=f"candidate_1|{unit_id}",
                unit_id=unit_id,
                arm="candidate_1",
                model=MODEL_ID,
                messages=messages,
                source_text=record.source,
                reference_text=record.target,
                line_number=record.line_number,
                temperature=None,
                max_tokens=max_tokens,
                reasoning_effort="none",
                metadata={**common, "candidate_number": 1},
            )
            trials.append(first)
            for number in range(2, CANDIDATES + 1):
                trials.append(
                    replace(
                        first,
                        trial_id=f"candidate_{number}|{unit_id}",
                        arm=f"candidate_{number}",
                        metadata={**common, "candidate_number": number},
                    )
                )
    expected = int(plan["cost_control"]["planned_api_calls"])
    if len(trials) != expected:
        raise ValueError(f"Expected {expected} trials; built {len(trials)}")
    return trials
