#!/usr/bin/env python3
"""Freeze four gold-blind Jev screen slices."""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ebiblebench.corpus import CorpusPair

CONFIRM = ROOT / "benchmark-data" / "gold-corruption-confirm-v1"
BON = ROOT / "benchmark-data" / "luna-sparse-panel-bon-v1" / "data" / "units.jsonl"
EXTRACT = Path(__file__).resolve().parent
VREF = Path("/Users/daniellosey/Frontier/EBibleBenchmarks/corpus/vref.txt")
SEED = 20260917
EXAMPLES = 8

WRONG_LANGS = (
    {"code": "fra", "name": "French"},
    {"code": "hau", "name": "Hausa"},
    {"code": "apw", "name": "Western Apache"},
    {"code": "kto", "name": "Kuot"},
    {"code": "shp", "name": "Shipibo-Conibo"},
    {"code": "amf", "name": "Hamer-Banna"},
    {"code": "mxq", "name": "Juquila Mixe"},
    {"code": "ian", "name": "Iatmul"},
)
WRONG_VERSES = ("MAT 10:33", "ACT 20:13", "ROM 7:19", "REV 9:15")
SCREEN_VERSES = {"LUK 22:9", "ACT 1:7", "EPH 6:5", "1PE 2:18"}
ENTITY_LANGS = (
    {"code": "fra", "name": "French"},
    {"code": "hau", "name": "Hausa"},
    {"code": "kto", "name": "Kuot"},
    {"code": "ian", "name": "Iatmul"},
    {"code": "mxq", "name": "Juquila Mixe"},
    {"code": "tgl", "name": "Tagalog"},
    {"code": "spy", "name": "Sabaot"},
    {"code": "hoy", "name": "Holiya"},
)
NAMES = {
    "god", "christ", "jesus", "paul", "peter", "john", "lord", "father", "isaiah",
    "jerusalem", "herod", "david", "solomon", "moses", "israel", "abraham",
    "mary", "joseph", "timothy", "melchizedek", "euphrates", "italy", "julius",
}
EXAMPLE_RE = re.compile(
    r"Example \d+:\nSource: (.*?)\nTranslation: (.*?)(?=\n\nExample |\Z)",
    re.S,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _slug(verse_id: str) -> str:
    return verse_id.replace(" ", "_").replace(":", "-")


def _examples_prompt(pairs: list[dict]) -> str:
    blocks = ["Relevant approved translation examples:"]
    for index, pair in enumerate(pairs, start=1):
        blocks.append(
            f"\nExample {index}:\nSource: {pair['source']}\nTranslation: {pair['gold']}"
        )
    return "\n".join(blocks)


def _write(name: str, units: list[dict]) -> str:
    path = EXTRACT / "data" / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    units = sorted(units, key=lambda row: row["unit_id"])
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in units),
        encoding="utf-8",
    )
    return _sha(path)


def _confirm_rows(code: str) -> list[dict]:
    path = CONFIRM / "data" / "corruptions" / f"{code}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _corpus_examples(source_file: str, target_file: str, eval_indices: set[int], salt: int) -> tuple[list[int], str]:
    pair = CorpusPair.load(source_file, target_file, VREF)
    pool = [index for index in pair.valid_indices if index not in eval_indices]
    indices = sorted(random.Random(SEED + salt).sample(pool, EXAMPLES))
    rows = [
        {"source": pair.source_lines[index].strip(), "gold": pair.target_lines[index].strip()}
        for index in indices
    ]
    return indices, _examples_prompt(rows)


def freeze_wrong_language() -> str:
    meta = json.loads((CONFIRM / "data" / "languages.json").read_text(encoding="utf-8"))
    by_code = {row["code"]: row for row in meta["languages"]}
    verses = json.loads((CONFIRM / "data" / "verses.json").read_text(encoding="utf-8"))
    eval_indices = {row["index"] for row in verses["verses"]}
    verse_by_id = {row["verse_id"]: row for row in verses["verses"]}
    golds = {}
    for language in WRONG_LANGS:
        for row in _confirm_rows(language["code"]):
            golds[(language["code"], row["verse_id"])] = row["gold"]
    units = []
    for lang_index, language in enumerate(WRONG_LANGS):
        donor = WRONG_LANGS[(lang_index + 1) % len(WRONG_LANGS)]
        example_indices, examples = _corpus_examples(
            meta["source"]["file"], by_code[language["code"]]["target_file"], eval_indices, lang_index
        )
        for verse_id in WRONG_VERSES:
            gold = golds[(language["code"], verse_id)]
            source = next(
                row["source"]
                for row in _confirm_rows(language["code"])
                if row["verse_id"] == verse_id
            )
            for kind, candidate, should_flag in (
                ("human", gold, False),
                ("wrong_language", golds[(donor["code"], verse_id)], True),
            ):
                units.append(
                    {
                        "unit_id": f"{language['code']}-{_slug(verse_id)}-{kind}",
                        "screen": "wrong_language",
                        "language_code": language["code"],
                        "language_name": language["name"],
                        "target_script": "Latin",
                        "verse_id": verse_id,
                        "source_index": verse_by_id[verse_id]["index"],
                        "source": source,
                        "candidate": candidate,
                        "break_type": kind,
                        "should_flag": should_flag,
                        "approved_examples_prompt": examples,
                        "example_indices": example_indices,
                        "gold_for_scoring_only": gold,
                        "donor_language": donor["code"] if should_flag else None,
                    }
                )
    return _write("wrong_language", units)


def _parse_examples(prompt: str) -> list[tuple[str, str]]:
    return [(match.group(1).strip(), match.group(2).strip()) for match in EXAMPLE_RE.finditer(prompt)]


def freeze_example_gate() -> str:
    units_in = [
        json.loads(line)
        for line in BON.read_text(encoding="utf-8").splitlines()
        if line
    ]
    by_slot: dict[int, list[dict]] = {}
    for unit in units_in:
        by_slot.setdefault(unit["shared_verse_slot"], []).append(unit)
    units = []
    for unit in units_in:
        examples = _parse_examples(unit["approved_examples_prompt"])
        if len(examples) < 10:
            raise SystemExit(f"Need 10 examples for {unit['unit_id']}")
        keep_src, keep_tgt = examples[0]
        _, mismatch_tgt = examples[9]
        context = examples[1:4]
        others = [
            other
            for other in by_slot[unit["shared_verse_slot"]]
            if other["language_code"] != unit["language_code"]
        ]
        donor = sorted(others, key=lambda row: row["language_code"])[0]
        donor_examples = _parse_examples(donor["approved_examples_prompt"])
        wrong_src, wrong_tgt = donor_examples[0]
        for kind, example_source, example_translation, should_keep in (
            ("keep", keep_src, keep_tgt, True),
            ("mismatch", keep_src, mismatch_tgt, False),
            ("wrong_language", wrong_src, wrong_tgt, False),
        ):
            units.append(
                {
                    "unit_id": f"{unit['unit_id']}-{kind}",
                    "screen": "example_gate",
                    "language_code": unit["language_code"],
                    "language_name": unit["language_name"],
                    "target_script": unit["target_script"],
                    "verse_id": unit["verse_reference"],
                    "source": unit["source_text"],
                    "example_source": example_source,
                    "example_translation": example_translation,
                    "approved_examples_prompt": _examples_prompt(
                        [{"source": src, "gold": tgt} for src, tgt in context]
                    ),
                    "break_type": kind,
                    "should_keep": should_keep,
                    "donor_language": donor["language_code"] if kind == "wrong_language" else None,
                    "gold_for_scoring_only": unit["reference_text"],
                }
            )
    return _write("example_gate", units)


def freeze_paraphrase() -> str:
    from sacrebleu.metrics import CHRF

    metric = CHRF(word_order=2)
    units = []
    for unit in (
        json.loads(line)
        for line in BON.read_text(encoding="utf-8").splitlines()
        if line
    ):
        texts = {int(row["number"]): row["text"] for row in unit["candidates"]}
        pairs = []
        for left in range(1, 9):
            for right in range(left + 1, 9):
                score = metric.sentence_score(texts[left], [texts[right]]).score
                pairs.append((score, left, right))
        farthest = min(pairs)
        closest = max(pairs)
        for kind, score, left, right, should_same in (
            ("closest", closest[0], closest[1], closest[2], True),
            ("farthest", farthest[0], farthest[1], farthest[2], False),
        ):
            units.append(
                {
                    "unit_id": f"{unit['unit_id']}-{kind}",
                    "screen": "paraphrase",
                    "language_code": unit["language_code"],
                    "language_name": unit["language_name"],
                    "target_script": unit["target_script"],
                    "verse_id": unit["verse_reference"],
                    "draft_a": texts[left],
                    "draft_b": texts[right],
                    "pair": [left, right],
                    "pair_chrf": score,
                    "break_type": kind,
                    "should_same": should_same,
                    "gold_for_scoring_only": unit["reference_text"],
                }
            )
    return _write("paraphrase", units)


def _entity_token(row: dict) -> str | None:
    token = str((row.get("details") or {}).get("source_token") or "")
    if any(character.isdigit() for character in token):
        return token
    if token.casefold() in NAMES:
        return token
    return None


def freeze_entity() -> str:
    meta = json.loads((CONFIRM / "data" / "languages.json").read_text(encoding="utf-8"))
    by_code = {row["code"]: row for row in meta["languages"]}
    verses = json.loads((CONFIRM / "data" / "verses.json").read_text(encoding="utf-8"))
    eval_indices = {row["index"] for row in verses["verses"]}
    units = []
    for lang_index, language in enumerate(ENTITY_LANGS):
        example_indices, examples = _corpus_examples(
            meta["source"]["file"], by_code[language["code"]]["target_file"], eval_indices, 100 + lang_index
        )
        chosen = []
        for row in _confirm_rows(language["code"]):
            if row["error_kind"] != "name_number" or row["verse_id"] in SCREEN_VERSES:
                continue
            entity = _entity_token(row)
            if not entity or any(item["verse_id"] == row["verse_id"] for item in chosen):
                continue
            chosen.append({**row, "entity": entity})
            if len(chosen) == 4:
                break
        if len(chosen) != 4:
            raise SystemExit(f"{language['code']} has {len(chosen)} entity verses")
        for row in chosen:
            for kind, candidate, should_present in (
                ("human", row["gold"], True),
                ("name_number", row["gold_corrupted"], False),
            ):
                units.append(
                    {
                        "unit_id": f"{language['code']}-{_slug(row['verse_id'])}-{kind}",
                        "screen": "entity",
                        "language_code": language["code"],
                        "language_name": language["name"],
                        "target_script": "Latin",
                        "verse_id": row["verse_id"],
                        "source": row["source"],
                        "candidate": candidate,
                        "entity": row["entity"],
                        "replaced": row.get("replaced"),
                        "inserted": row.get("inserted"),
                        "break_type": kind,
                        "should_present": should_present,
                        "approved_examples_prompt": examples,
                        "example_indices": example_indices,
                        "gold_for_scoring_only": row["gold"],
                    }
                )
    return _write("entity", units)


def main() -> None:
    hashes = {
        "wrong_language": freeze_wrong_language(),
        "example_gate": freeze_example_gate(),
        "paraphrase": freeze_paraphrase(),
        "entity": freeze_entity(),
    }
    counts = {
        name: sum(1 for _ in (EXTRACT / "data" / f"{name}.jsonl").read_text().splitlines() if _)
        for name in hashes
    }
    provenance = {
        "status": "frozen",
        "seed": SEED,
        "wrong_language_parent": "gold-corruption-confirm-v1",
        "wrong_language_verses": list(WRONG_VERSES),
        "wrong_language_disjoint_from": list(SCREEN_VERSES),
        "example_gate_parent": "luna-sparse-panel-bon-v1",
        "paraphrase_parent": "luna-sparse-panel-bon-v1",
        "entity_parent": "gold-corruption-confirm-v1",
        "entity_languages": [row["code"] for row in ENTITY_LANGS],
        "units": counts,
        "sha256": hashes,
        "gold_in_jsonl": "scoring_only",
        "do_not_regenerate": True,
    }
    (EXTRACT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
