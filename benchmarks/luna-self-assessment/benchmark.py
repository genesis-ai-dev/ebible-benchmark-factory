"""Luna translations followed by a machine-readable self-quality estimate."""

from __future__ import annotations

import json
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.models import Message, TrialSpec


MODEL_ID = "openai/gpt-5.6-luna"
SPARSE_CODES = {"aii", "lif", "gaq", "usa", "mpj", "kgk", "tzo", "wbi"}
OLD_CONTRACT = (
    "Enclose only the final translation in <translation></translation> tags. "
    "Provide no explanation."
)
NEW_CONTRACT = """Produce the translation first. Then assess the translation you just wrote.
Return exactly these three fields and no explanation:
<translation>FINAL TRANSLATION ONLY</translation>
<quality_score>INTEGER FROM 0 TO 100</quality_score>
<needs_review>true OR false</needs_review>

The quality score is your estimated probability, as a percentage, that a fluent bilingual reviewer would accept the translation without any meaning-changing correction. Judge preservation of every proposition, participant and semantic role, negation, number, quantity, time, quotation, and discourse relation, as well as target-language vocabulary, morphology, grammar, spelling, and naturalness. Use 90-100 only when highly confident; 70-89 for likely acceptable translations with minor risk; 40-69 when correction is probably needed; and 0-39 for serious uncertainty, omissions, or target-language failure. Set needs_review to true exactly when quality_score is below 70. Do not revise the translation after assigning the score."""


def build_trials(context):
    plan = context.plan.data
    parent = plan["prompt_parent"]
    path = (Path(__file__).parent / parent["trials_file"]).resolve()
    if file_sha256(path) != parent["trials_sha256"]:
        raise ValueError("Frozen Luna language-profile parent changed")
    parent_rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    selected = [
        row
        for row in parent_rows
        if row["metadata"]["resource_tier"] == "sparse"
        and row["metadata"]["language_code"] in SPARSE_CODES
    ]
    if len(selected) != 40:
        raise ValueError(f"Expected forty sparse-language parent prompts; got {len(selected)}")
    execution = plan["execution"]
    if (
        execution["model"] != MODEL_ID
        or execution["reasoning_effort"] != "none"
        or execution.get("temperature") is not None
    ):
        raise ValueError("Self-assessment benchmark requires exact Luna, reasoning off")

    trials = []
    for parent_row in selected:
        messages = parent_row["messages"]
        if len(messages) != 2 or messages[0]["content"].count(OLD_CONTRACT) != 1:
            raise ValueError("Unexpected parent translation contract")
        system = messages[0]["content"].replace(OLD_CONTRACT, NEW_CONTRACT)
        trial_messages = (
            Message("system", system),
            Message(messages[1]["role"], messages[1]["content"]),
        )
        metadata = parent_row["metadata"]
        code = metadata["language_code"]
        slot = int(metadata["shared_verse_slot"])
        trials.append(
            TrialSpec(
                trial_id=f"self_assessed|{code}|slot-{slot:02d}",
                unit_id=f"self-assessment|{code}|slot-{slot:02d}",
                arm="self_assessed",
                model=MODEL_ID,
                messages=trial_messages,
                source_text=parent_row["source_text"],
                reference_text=parent_row["reference_text"],
                line_number=int(parent_row["line_number"]),
                temperature=None,
                max_tokens=int(parent_row["max_tokens"]) + 96,
                reasoning_effort="none",
                metadata={
                    **metadata,
                    "assessment_schema": "translation_quality_score_needs_review_v1",
                    "quality_score_definition": (
                        "estimated percent probability a fluent bilingual reviewer "
                        "accepts without meaning-changing correction"
                    ),
                    "needs_review_threshold": 70,
                    "parent_trial_id": parent_row["trial_id"],
                    "parent_prompt_hash": parent_row["prompt_hash"],
                    "parent_run_id": parent["run_id"],
                    "translation_examples_and_user_message_inherited": True,
                },
            )
        )
    if len(trials) != int(plan["cost_control"]["planned_api_calls"]):
        raise ValueError("Planned call count changed")
    return trials
