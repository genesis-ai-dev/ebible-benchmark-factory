"""Generate and freeze source-only English semantic scaffolds."""

from __future__ import annotations

import concurrent.futures
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


ROOT = Path(__file__).resolve().parents[2]


def _install_hybrid_tls() -> None:
    import importlib.util
    import sys

    name = "_ebible_hybrid_tls"
    existing = sys.modules.get(name)
    if existing is not None:
        existing.install()
        return
    path = ROOT / "src" / "ebiblebench" / "hybrid_tls.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    module.install()


_install_hybrid_tls()

DATA = Path(__file__).parent / "data"
INDICES = Path(__file__).parents[1] / "luna-language-profile/data/evaluation_indices.json"
MODEL = "openai/gpt-5.6-luna"


SYSTEM = """You are a source-language semantic analyst, not a translator.
Rewrite the supplied English Bible verse into a concise, explicit meaning
scaffold for a different translation model. Preserve every proposition,
participant, relation, quantifier, negation, tense, and discourse connection.
Resolve likely English polysemy from local wording. Explicitly distinguish any
easy-to-confuse sense. Prefer a one-to-one explicit paraphrase: do not expand a
phrase into possible implications or supply unstated objects, causes, purposes,
benefits, motivations, or background. Do not add interpretation, theology,
target-language words, translation advice, or stylistic commentary. Return
only the scaffold inside <scaffold></scaffold> tags."""


def _generate(client: OpenAI, index: int, source: str) -> dict:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"English source verse:\n{source}"},
        ],
        max_tokens=300,
        extra_body={
            "provider": {"sort": "throughput"},
            "reasoning": {"enabled": False},
        },
    )
    raw = (response.choices[0].message.content or "").strip()
    if "<scaffold>" not in raw or "</scaffold>" not in raw:
        raise ValueError(f"Missing scaffold tags for line {index + 1}")
    scaffold = raw.split("<scaffold>", 1)[1].split("</scaffold>", 1)[0].strip()
    usage = response.usage
    details = getattr(usage, "completion_tokens_details", None)
    return {
        "target_index": index,
        "source_text": source,
        "scaffold": scaffold,
        "raw_output": raw,
        "requested_model": MODEL,
        "actual_model": response.model,
        "provider": getattr(response, "provider", ""),
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "reasoning_tokens": int(getattr(details, "reasoning_tokens", 0) or 0),
        "cost": float(getattr(usage, "cost", 0.0) or 0.0),
        "finish_reason": str(response.choices[0].finish_reason or ""),
    }


def main() -> None:
    corpus_dir = Path(os.environ["EBIBLE_CORPUS_DIR"])
    source_lines = (corpus_dir / "eng-engULB.txt").read_text(encoding="utf-8").splitlines()
    indices = json.loads(INDICES.read_text(encoding="utf-8"))
    load_dotenv()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("OPENROUTER_API_KEY is not configured")
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, timeout=120)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        futures = [
            executor.submit(_generate, client, index, source_lines[index].strip())
            for index in indices
        ]
        rows = [future.result() for future in futures]
    rows.sort(key=lambda row: indices.index(row["target_index"]))
    if any(row["actual_model"] != MODEL for row in rows):
        raise ValueError("Scaffold generation did not use exact Luna")
    if any(row["reasoning_tokens"] for row in rows):
        raise ValueError("Scaffold generation unexpectedly used reasoning tokens")
    DATA.mkdir(parents=True, exist_ok=True)
    output = DATA / "semantic_scaffolds.json"
    output.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "model": MODEL,
                "method": "source-only explicit semantic decomposition",
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(output)
    print(f"reported cost: ${sum(row['cost'] for row in rows):.6f}")


if __name__ == "__main__":
    main()
