#!/usr/bin/env python3
"""Reference-free MetricX-24 QE scoring for any immutable benchmark run."""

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
    rows = [
        json.loads(line)
        for line in (run / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    if manifest.get("status") != "complete" or not rows:
        raise ValueError("MetricX scoring requires a complete nonempty run")
    if any(row["completion"].get("error") for row in rows):
        raise ValueError("MetricX diagnostic requires usable stored outputs")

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
            features = []
            for row in batch_rows:
                encoded = tokenizer(
                    f"source: {row['source_text']} candidate: {row['translated_text']}",
                    max_length=args.max_input_length,
                    truncation=True,
                    padding=False,
                )
                encoded["input_ids"] = encoded["input_ids"][:-1]
                encoded["attention_mask"] = encoded["attention_mask"][:-1]
                features.append(encoded)
            inputs = tokenizer.pad(features, padding=True, return_tensors="pt")
            predictions = model(**inputs).predictions.float().cpu().tolist()
            for row, prediction in zip(batch_rows, predictions):
                scored.append(
                    {
                        "trial_id": row["trial_id"],
                        "unit_id": row["unit_id"],
                        "arm": row["arm"],
                        "verse_reference": row["metadata"].get("verse_reference"),
                        "metricx_qe_error": float(prediction),
                    }
                )
            print(f"[{min(start + args.batch_size, len(rows))}/{len(rows)}] scored")
    payload = {
        "status": "complete reference-free rescore",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": manifest["run_id"],
        "trials_sha256": file_sha256(run / "trials.jsonl"),
        "metric": "MetricX-24 Hybrid-QE predicted error; lower is better",
        "reference_used": False,
        "model": args.model,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "tokenizer": args.tokenizer,
        "tokenizer_revision": tokenizer.init_kwargs.get("_commit_hash"),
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
