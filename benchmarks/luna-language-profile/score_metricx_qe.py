#!/usr/bin/env python3
"""Rescore an immutable Luna run with reference-free MetricX-24-QE.

The official MetricX repository must be on ``PYTHONPATH`` so this script imports
Google's unmodified ``metricx24.models.MT5ForRegression`` implementation.
No translation API calls are made.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from metricx24 import models


DEFAULT_MODEL = "google/metricx-24-hybrid-large-v2p6-bfloat16"
DEFAULT_TOKENIZER = "google/mt5-large"
OFFICIAL_SOURCE_COMMIT = "fc4978eb064670f7cc33e93ea4f52d38396b8ae6"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows(run: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (run / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]


def tokenize_batch(tokenizer, rows: list[dict], maximum: int) -> dict:
    features = []
    for row in rows:
        text = f"source: {row['source_text']} candidate: {row['translated_text']}"
        encoded = tokenizer(
            text,
            max_length=maximum,
            truncation=True,
            padding=False,
        )
        # Match Google's official MetricX-24 inference preprocessing.
        encoded["input_ids"] = encoded["input_ids"][:-1]
        encoded["attention_mask"] = encoded["attention_mask"][:-1]
        features.append(encoded)
    return tokenizer.pad(features, padding=True, return_tensors="pt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-input-length", type=int, default=1536)
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()

    run = args.run.expanduser().resolve()
    output = (args.output or (run / "metricx-qe.json")).expanduser().resolve()
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    rows = load_rows(run)
    if manifest.get("status") != "complete" or len(rows) != 100:
        raise ValueError("MetricX-QE scoring requires the immutable 100-row full run")
    if any(row["completion"].get("error") for row in rows):
        raise ValueError("This post-hoc profile expects the 100 usable stored outputs")

    torch.set_num_threads(args.threads)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.tokenizer)
    model = models.MT5ForRegression.from_pretrained(
        args.model,
        torch_dtype="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()

    started = time.monotonic()
    scored = []
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch_rows = rows[start : start + args.batch_size]
            inputs = tokenize_batch(tokenizer, batch_rows, args.max_input_length)
            predictions = model(**inputs).predictions.float().cpu().tolist()
            for row, prediction in zip(batch_rows, predictions):
                scored.append(
                    {
                        "trial_id": row["trial_id"],
                        "unit_id": row["unit_id"],
                        "language_code": row["metadata"]["language_code"],
                        "language_name": row["metadata"]["language_name"],
                        "resource_tier": row["metadata"]["resource_tier"],
                        "shared_verse_slot": row["metadata"]["shared_verse_slot"],
                        "verse_reference": row["metadata"]["verse_reference"],
                        "metricx_qe_error": float(prediction),
                    }
                )
            print(f"[{min(start + args.batch_size, len(rows))}/{len(rows)}] scored")

    if len(scored) != len(rows) or {row["trial_id"] for row in scored} != {
        row["trial_id"] for row in rows
    }:
        raise ValueError("MetricX output is not a complete one-to-one trial match")
    payload = {
        "status": "complete post-hoc reference-free rescore",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": manifest["run_id"],
        "trials_sha256": file_sha256(run / "trials.jsonl"),
        "metric": "MetricX-24 Hybrid-QE predicted error; lower is better",
        "reference_used": False,
        "model": args.model,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "tokenizer": args.tokenizer,
        "tokenizer_revision": tokenizer.init_kwargs.get("_commit_hash"),
        "official_source_repository": "https://github.com/google-research/metricx",
        "official_source_commit": OFFICIAL_SOURCE_COMMIT,
        "maximum_input_length": args.max_input_length,
        "dtype": str(next(model.parameters()).dtype),
        "device": str(next(model.parameters()).device),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "python_version": platform.python_version(),
        "elapsed_seconds": time.monotonic() - started,
        "rows": scored,
    }
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
