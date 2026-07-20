"""Flexible YAML research plans with a small required core."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


REQUIRED_TOP_LEVEL = (
    "schema_version",
    "name",
    "question",
    "decision",
    "baseline_arm",
    "primary_metric",
    "corpus",
    "sampling",
    "execution",
)


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    return value


@dataclass(frozen=True)
class ResearchPlan:
    path: Path
    data: Mapping[str, Any]

    @classmethod
    def load(cls, path: str | Path) -> "ResearchPlan":
        resolved = Path(path).expanduser().resolve()
        payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Research plan must be a YAML mapping")
        plan = cls(resolved, _expand(payload))
        plan.validate()
        return plan

    def validate(self) -> None:
        missing = [key for key in REQUIRED_TOP_LEVEL if key not in self.data]
        if missing:
            raise ValueError(f"Research plan is missing: {', '.join(missing)}")
        if self.data["schema_version"] != 1:
            raise ValueError("Only research-plan schema_version 1 is supported")
        if self.data["primary_metric"] not in {
            "chrf",
            "bleu",
            "ter",
            "capped_word_edits",
        }:
            raise ValueError(
                "primary_metric must be chrf, bleu, ter, or capped_word_edits"
            )
        for section in ("corpus", "sampling", "execution"):
            if not isinstance(self.data[section], dict):
                raise ValueError(f"{section} must be a mapping")
        for key in ("source_file", "target_file"):
            if key not in self.data["corpus"]:
                raise ValueError(f"corpus.{key} is required")
        for key in ("sample_size", "approved_pool_size", "seed"):
            if key not in self.data["sampling"]:
                raise ValueError(f"sampling.{key} is required")
        if "model" not in self.data["execution"]:
            raise ValueError("execution.model is required")

    def resolve_path(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else (self.path.parent / path).resolve()

    def corpus_path(self, key: str) -> Path | None:
        value = self.data["corpus"].get(key)
        return self.resolve_path(value) if value else None

    @property
    def signature(self) -> str:
        encoded = json.dumps(self.data, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return dict(self.data)
