"""Model-provider adapters. OpenRouter is supported out of the box."""

from __future__ import annotations

import os
from typing import Protocol, Sequence

from .models import Completion, Message


class CompletionProvider(Protocol):
    def complete(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        temperature: float | None,
        max_tokens: int,
        reasoning_effort: str | None = None,
    ) -> Completion: ...


class OpenRouterProvider:
    """Call OpenRouter through its OpenAI-compatible API.

    Credentials are read at runtime and never added to manifests or results.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        timeout: float = 120.0,
        provider_sort: str = "throughput",
        provider_routing: dict | None = None,
        reasoning_enabled: bool = False,
        reasoning_effort: str | None = None,
    ):
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass
        key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise ValueError("OPENROUTER_API_KEY is not configured")
        from openai import OpenAI

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=key,
            timeout=timeout,
        )
        self.provider_sort = provider_sort
        # Extra OpenRouter provider preferences (e.g. ``only``), merged over sort.
        self.provider_routing = dict(provider_routing or {})
        if reasoning_enabled and reasoning_effort is not None:
            raise ValueError(
                "Use reasoning_enabled or reasoning_effort, not both"
            )
        self.reasoning_effort = reasoning_effort or (
            "medium" if reasoning_enabled else "none"
        )
        self.reasoning_config(self.reasoning_effort)

    @staticmethod
    def reasoning_config(effort: str) -> dict[str, str | bool]:
        allowed = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
        if effort not in allowed:
            raise ValueError(
                f"Unsupported reasoning effort {effort!r}; choose {sorted(allowed)}"
            )
        if effort == "none":
            return {"enabled": False}
        return {"effort": effort}

    def complete(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        temperature: float | None,
        max_tokens: int,
        reasoning_effort: str | None = None,
    ) -> Completion:
        effective_reasoning_effort = reasoning_effort or self.reasoning_effort
        request = {
            "model": model,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in messages
            ],
            "max_tokens": max_tokens,
            "extra_body": {
                "provider": {"sort": self.provider_sort, **self.provider_routing},
                "reasoning": self.reasoning_config(effective_reasoning_effort),
            },
        }
        if temperature is not None:
            request["temperature"] = temperature
        response = self.client.chat.completions.create(**request)
        text = (response.choices[0].message.content or "").strip()
        extra = getattr(response, "model_extra", None) or {}
        usage = getattr(response, "usage", None)
        provider = getattr(response, "provider", "") or extra.get("provider", "")
        cost = getattr(usage, "cost", None) if usage is not None else None
        if cost is None and isinstance(extra.get("usage"), dict):
            cost = extra["usage"].get("cost")
        completion_details = (
            getattr(usage, "completion_tokens_details", None)
            if usage is not None
            else None
        )
        reasoning_tokens = int(
            getattr(completion_details, "reasoning_tokens", 0) or 0
        )
        if not reasoning_tokens and isinstance(extra.get("usage"), dict):
            details = extra["usage"].get("completion_tokens_details") or {}
            if isinstance(details, dict):
                reasoning_tokens = int(details.get("reasoning_tokens") or 0)
        return Completion(
            text=text,
            response_id=getattr(response, "id", "") or "",
            requested_model=model,
            actual_model=getattr(response, "model", "") or "",
            provider=provider or "",
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            reasoning_tokens=reasoning_tokens,
            cost=float(cost) if cost is not None else None,
            finish_reason=str(response.choices[0].finish_reason or ""),
        )


class FunctionProvider:
    """Deterministic adapter for tests and local dry runs."""

    def __init__(self, function):
        self.function = function

    def complete(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        temperature: float | None,
        max_tokens: int,
        reasoning_effort: str | None = None,
    ) -> Completion:
        text = self.function(messages, model=model)
        return Completion(
            text=text,
            requested_model=model,
            actual_model=model,
            provider="function",
        )
