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
        temperature: float,
        max_tokens: int,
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
        reasoning_enabled: bool = False,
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
        self.reasoning_enabled = reasoning_enabled

    def complete(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> Completion:
        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": message.role, "content": message.content} for message in messages],
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body={
                "provider": {"sort": self.provider_sort},
                "reasoning": {"enabled": self.reasoning_enabled},
            },
        )
        text = (response.choices[0].message.content or "").strip()
        extra = getattr(response, "model_extra", None) or {}
        usage = getattr(response, "usage", None)
        provider = getattr(response, "provider", "") or extra.get("provider", "")
        cost = getattr(usage, "cost", None) if usage is not None else None
        if cost is None and isinstance(extra.get("usage"), dict):
            cost = extra["usage"].get("cost")
        return Completion(
            text=text,
            response_id=getattr(response, "id", "") or "",
            requested_model=model,
            actual_model=getattr(response, "model", "") or "",
            provider=provider or "",
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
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
        temperature: float,
        max_tokens: int,
    ) -> Completion:
        text = self.function(messages, model=model)
        return Completion(
            text=text,
            requested_model=model,
            actual_model=model,
            provider="function",
        )
