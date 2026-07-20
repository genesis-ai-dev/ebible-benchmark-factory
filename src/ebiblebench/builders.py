"""High-level builders for the common paired translation pattern."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .experiment import ExperimentContext
from .models import TrialSpec
from .prompts import translation_messages


@dataclass(frozen=True)
class TranslationArm:
    name: str
    instruction: str = ""
    retrieved_examples: int | None = None
    retrieval_strategy: str = "branching"
    history_mode: str = "none"  # none, source, gold
    model: str | None = None


def build_translation_trials(
    context: ExperimentContext,
    arms: Sequence[TranslationArm],
) -> list[TrialSpec]:
    plan = context.plan.data
    execution = plan["execution"]
    retrieval_default = int(plan.get("retrieval", {}).get("examples", 10))
    language = plan.get("languages", {})
    trials: list[TrialSpec] = []
    for unit in context.units:
        record = context.corpus.record(unit.target_index)
        for arm in arms:
            if arm.history_mode not in {"none", "source", "gold"}:
                raise ValueError(f"Unsupported history_mode: {arm.history_mode}")
            count = retrieval_default if arm.retrieved_examples is None else arm.retrieved_examples
            examples = context.retrieve(unit, count, arm.retrieval_strategy)
            history = unit.history_indices if arm.history_mode != "none" else ()
            messages = translation_messages(
                corpus=context.corpus,
                target_index=unit.target_index,
                examples=examples,
                history_indices=history,
                instruction=arm.instruction,
                include_history_source=arm.history_mode in {"source", "gold"},
                include_history_target=arm.history_mode == "gold",
                source_language=language.get("source"),
                target_language=language.get("target"),
            )
            trials.append(
                TrialSpec(
                    trial_id=f"{arm.name}|{unit.unit_id}",
                    unit_id=unit.unit_id,
                    arm=arm.name,
                    model=arm.model or str(execution["model"]),
                    messages=messages,
                    source_text=record.source,
                    reference_text=record.target,
                    line_number=record.line_number,
                    temperature=float(execution.get("temperature", 0.0)),
                    max_tokens=int(execution.get("max_tokens", 500)),
                    metadata={
                        "target_index": unit.target_index,
                        "verse_reference": record.verse_reference,
                        "example_indices": [example.index for example in examples],
                        "history_indices": list(history),
                        "retrieval_strategy": arm.retrieval_strategy,
                        "retrieved_example_count": len(examples),
                        "history_mode": arm.history_mode,
                    },
                )
            )
    return trials
