"""Serializable contracts shared by benchmark builders and the runner."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class Message:
    role: str
    content: str

    def __post_init__(self) -> None:
        if self.role not in {"system", "user", "assistant"}:
            raise ValueError(f"Unsupported message role: {self.role}")
        if not self.content.strip():
            raise ValueError("Message content cannot be empty")


@dataclass(frozen=True)
class TrialSpec:
    """One randomized experimental call.

    ``unit_id`` is the pairing key. Every compared arm should normally contain
    exactly the same unit IDs.
    """

    trial_id: str
    unit_id: str
    arm: str
    model: str
    messages: Sequence[Message]
    source_text: str
    reference_text: str
    line_number: int | None = None
    output_tag: str | None = "translation"
    require_output_tag: bool = True
    temperature: float | None = 0.0
    max_tokens: int = 500
    reasoning_effort: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.trial_id or not self.unit_id or not self.arm:
            raise ValueError("trial_id, unit_id, and arm are required")
        if not self.model:
            raise ValueError("model is required")
        if not self.messages:
            raise ValueError("At least one message is required")
        if not self.source_text.strip() or not self.reference_text.strip():
            raise ValueError("Source and reference text are required")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if self.reasoning_effort not in {
            None,
            "none",
            "minimal",
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        }:
            raise ValueError(f"Unsupported reasoning effort: {self.reasoning_effort}")

    @property
    def prompt_hash(self) -> str:
        payload = json.dumps(
            [asdict(message) for message in self.messages],
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["messages"] = [asdict(message) for message in self.messages]
        payload["prompt_hash"] = self.prompt_hash
        payload["metadata"] = dict(self.metadata)
        return payload


@dataclass
class Completion:
    text: str
    response_id: str = ""
    requested_model: str = ""
    actual_model: str = ""
    provider: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cost: float | None = None
    finish_reason: str = ""
    error: str = ""
    attempts: int = 1


@dataclass
class TrialResult:
    trial: TrialSpec
    raw_output: str
    translated_text: str
    metrics: Mapping[str, float]
    completion: Completion
    format_contract_complete: bool
    format_repair_used: bool
    completed_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.trial.to_dict(),
            "raw_output": self.raw_output,
            "translated_text": self.translated_text,
            "metrics": dict(self.metrics),
            "completion": asdict(self.completion),
            "format_contract_complete": self.format_contract_complete,
            "format_repair_used": self.format_repair_used,
            "completed_at": self.completed_at,
        }
