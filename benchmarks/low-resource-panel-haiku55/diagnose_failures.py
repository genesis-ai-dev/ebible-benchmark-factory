#!/usr/bin/env python3
"""Replay failed Haiku 5.5 trials with full raw-response logging.

Diagnostic only: sends the exact stored messages of selected trials to
OpenRouter under named config variants and writes every raw JSON response to
an output directory. It never touches the harness run directories.

Usage:
  python diagnose_failures.py RUN_DIR OUT_DIR --variants same,no_reasoning \
      [--select failed|k10] [--budget-usd 0.5]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import urllib.error
import urllib.request

URL = "https://openrouter.ai/api/v1/chat/completions"

# Each variant edits the harness request (model, messages, max_tokens,
# provider sort=throughput, reasoning effort=low, temperature omitted).
VARIANTS = {
    "same": {},
    "no_reasoning": {"reasoning": {"enabled": False}},
    "reasoning_none_effort": {"reasoning": {"effort": "none"}},
    "max_tokens_x4": {"max_tokens_mult": 4},
    "anthropic_provider": {
        "provider": {"order": ["anthropic"], "allow_fallbacks": False}
    },
    "no_reasoning_anthropic": {
        "reasoning": {"enabled": False},
        "provider": {"order": ["anthropic"], "allow_fallbacks": False},
    },
}


def post(key: str, payload: dict) -> tuple[int, dict]:
    request = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            status, text = response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        status, text = exc.code, exc.read().decode("utf-8", "replace")
    try:
        return status, json.loads(text)
    except ValueError:
        return status, {"non_json_body": text}


def build_request(row: dict, variant: dict) -> dict:
    request = {
        "model": row["model"],
        "messages": row["messages"],
        "max_tokens": int(row["max_tokens"]) * int(variant.get("max_tokens_mult", 1)),
        "provider": variant.get("provider", {"sort": "throughput"}),
        "reasoning": variant.get("reasoning", {"effort": row["reasoning_effort"]}),
        "usage": {"include": True},
    }
    return request


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--variants", required=True)
    parser.add_argument("--select", choices=["failed", "k10"], default="failed")
    parser.add_argument("--budget-usd", type=float, default=0.5)
    args = parser.parse_args()

    key = os.environ["OPENROUTER_API_KEY"]
    rows = [
        json.loads(line)
        for line in (args.run_dir / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    if args.select == "failed":
        rows = [row for row in rows if row["completion"]["error"]]
    else:
        rows = [row for row in rows if row["metadata"]["retrieved_example_count"] == 10]
    rows.sort(key=lambda row: row["unit_id"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    spent = 0.0
    for name in args.variants.split(","):
            variant = VARIANTS[name]
            out = args.out_dir / f"{name}.jsonl"
            with out.open("a", encoding="utf-8") as handle:
                for row in rows:
                    if spent > args.budget_usd:
                        raise SystemExit(f"Budget exceeded: ${spent:.4f}")
                    request = build_request(row, variant)
                    started = time.perf_counter()
                    status_code, body = post(key, request)
                    latency_ms = (time.perf_counter() - started) * 1000
                    cost = float((body.get("usage") or {}).get("cost") or 0)
                    spent += cost
                    record = {
                        "variant": name,
                        "trial_id": row["trial_id"],
                        "unit_id": row["unit_id"],
                        "status_code": status_code,
                        "latency_ms": latency_ms,
                        "request": {k: v for k, v in request.items() if k != "messages"},
                        "prompt_hash": row["prompt_hash"],
                        "response": body,
                    }
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                    choice = (body.get("choices") or [{}])[0]
                    message = choice.get("message") or {}
                    usage = body.get("usage") or {}
                    details = usage.get("completion_tokens_details") or {}
                    print(
                        f"{name:24s} {row['unit_id'][-28:]:28s} {status_code} "
                        f"prov={body.get('provider')} fr={choice.get('finish_reason')} "
                        f"native={choice.get('native_finish_reason')} "
                        f"ct={usage.get('completion_tokens')} rt={details.get('reasoning_tokens')} "
                        f"content_len={len(message.get('content') or '')} "
                        f"reasoning_len={len(message.get('reasoning') or '')} cost={cost:.6f}"
                    )
    print(f"Total reported cost: ${spent:.6f}")


if __name__ == "__main__":
    main()
