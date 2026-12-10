"""Induce and freeze one reusable Usarufa grammar guide from approved bitext."""

from __future__ import annotations

import json
import os
import random
import re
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
APPROVED = Path(__file__).parents[1] / "luna-language-profile/data/approved_indices.json"
MODEL = "anthropic/claude-sonnet-4.6"
SEED = 20260722
PAIR_COUNT = 80
TOKEN_RE = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*", re.UNICODE)

SYSTEM = """You are a careful descriptive linguist inducing a practical grammar
from gold English–Usarufa parallel sentences. Produce a compact guide for a
different translation model. Infer only recurring evidence-supported patterns.
Prioritize basic clause and constituent order; subject, object, possession,
case and participant-role marking; pronouns and number; verb morphology,
tense/aspect/mood; negation; questions; quotations; coordination; and discourse
connectors. Explain how English relations tend to be expressed in Usarufa and
include short attested Usarufa snippets from the supplied pairs. Clearly label
uncertain or variable patterns. Do not provide a verse-specific translation,
a vocabulary list of content words, cultural or theological interpretation, or
claims unsupported by repeated examples. Keep the guide under 650 words and
return only <guide>...</guide>."""


def token_count(text: str) -> int:
    return len(TOKEN_RE.findall(text))


def main() -> None:
    corpus = Path(os.environ["EBIBLE_CORPUS_DIR"])
    source_lines = (corpus / "eng-engULB.txt").read_text(encoding="utf-8").splitlines()
    target_lines = (corpus / "usa-usa.txt").read_text(encoding="utf-8").splitlines()
    approved = json.loads(APPROVED.read_text(encoding="utf-8"))
    eligible = [
        index
        for index in approved
        if 6 <= token_count(source_lines[index]) <= 28
        and 4 <= token_count(target_lines[index]) <= 45
    ]
    random.Random(SEED).shuffle(eligible)
    selected = sorted(eligible[:PAIR_COUNT])
    if len(selected) != PAIR_COUNT:
        raise ValueError("Not enough eligible approved pairs")
    pairs = "\n\n".join(
        f"Pair {number}\nEnglish: {source_lines[index].strip()}\n"
        f"Usarufa: {target_lines[index].strip()}"
        for number, index in enumerate(selected, 1)
    )
    print(
        f"prepared {len(selected)} approved pairs "
        f"({len(pairs.encode('utf-8'))} UTF-8 bytes)",
        flush=True,
    )

    load_dotenv()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("OPENROUTER_API_KEY is not configured")
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, timeout=180)
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": pairs},
        ],
        max_tokens=2400,
        extra_body={
            "provider": {"sort": "throughput"},
            "reasoning": {"enabled": False},
        },
    )
    print("received grammar-guide response", flush=True)
    raw = (response.choices[0].message.content or "").strip()
    if "<guide>" not in raw or "</guide>" not in raw:
        raise ValueError("Missing guide tags")
    guide = raw.split("<guide>", 1)[1].split("</guide>", 1)[0].strip()
    usage = response.usage
    details = getattr(usage, "completion_tokens_details", None)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "generation_model": MODEL,
        "method": "one_time_descriptive_grammar_induction_from_approved_bitext",
        "selection_seed": SEED,
        "approved_pair_indices": selected,
        "guide": guide,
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
    if payload["actual_model"] != MODEL or payload["reasoning_tokens"]:
        raise ValueError("Guide generation model or reasoning policy changed")
    DATA.mkdir(parents=True, exist_ok=True)
    output = DATA / "grammar_guide.json"
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(output)
    print(f"reported cost: ${payload['cost']:.6f}")


if __name__ == "__main__":
    main()
