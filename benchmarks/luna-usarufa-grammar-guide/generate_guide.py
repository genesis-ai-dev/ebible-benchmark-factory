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
DATA = Path(__file__).parent / "data"
APPROVED = Path(__file__).parents[1] / "luna-language-profile/data/approved_indices.json"
MODEL = "anthropic/claude-sonnet-4.6"
SEED = 20260722
PAIR_COUNT = 80
TOKEN_RE = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*", re.UNICODE)
PHENOMENA = {
    "first_second_person": re.compile(r"\b(i|me|my|we|us|our|you|your)\b", re.I),
    "third_person": re.compile(r"\b(he|him|his|she|her|they|them|their)\b", re.I),
    "negation": re.compile(r"\b(no|not|never|without|neither|nor)\b", re.I),
    "question": re.compile(r"\?"),
    "quotation": re.compile(r"[“”\"]"),
    "possession": re.compile(r"\b(my|your|his|her|our|their|god's|lord's)\b", re.I),
    "coordination": re.compile(r"\b(and|but|then|after|because|so)\b", re.I),
    "tense_aspect_modality": re.compile(
        r"\b(will|would|shall|should|had|has|have|was|were|may|might|must)\b",
        re.I,
    ),
}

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
claims unsupported by repeated examples. Distinguish singular and plural
pronouns only when the data supports the contrast, and do not label a
construction imperative merely because the English is imperative. Every rule
must cite at least two supplied pair numbers with short attested snippets; omit
a rule when two examples do not support it. Keep the guide under 800 words and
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
    selected_set: set[int] = set()
    labels: dict[int, list[str]] = {}
    quota = 8
    for name, pattern in PHENOMENA.items():
        candidates = [
            index
            for index in eligible
            if pattern.search(source_lines[index])
        ]
        random.Random(f"{SEED}:{name}").shuffle(candidates)
        additions = [index for index in candidates if index not in selected_set][:quota]
        for index in additions:
            selected_set.add(index)
            labels.setdefault(index, []).append(name)
    remaining = [index for index in eligible if index not in selected_set]
    random.Random(f"{SEED}:fill").shuffle(remaining)
    selected_set.update(remaining[: PAIR_COUNT - len(selected_set)])
    selected = sorted(selected_set)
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
        "selection_method": "phenomenon_stratified_then_seeded_fill",
        "phenomenon_patterns": {
            name: pattern.pattern for name, pattern in PHENOMENA.items()
        },
        "selection_labels": {
            str(index): labels.get(index, ["fill"]) for index in selected
        },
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
