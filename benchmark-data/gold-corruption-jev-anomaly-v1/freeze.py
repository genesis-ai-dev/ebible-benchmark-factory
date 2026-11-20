#!/usr/bin/env python3
"""Freeze a gold-blind Jev anomaly slice from gold-corruption-confirm-v1."""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ebiblebench.corpus import CorpusPair
from ebiblebench.corruption_fitness import Item, ProjectMemory, from_flag, load_flag

CONFIRM = ROOT / "benchmark-data" / "gold-corruption-confirm-v1"
EXTRACT = Path(__file__).resolve().parent
L0003 = ROOT / "benchmark-data" / "gold-corruption-v1" / "saved" / "l0003.py"
VREF = Path("/Users/daniellosey/Frontier/EBibleBenchmarks/corpus/vref.txt")
SEED = 20260917
EXAMPLES = 8

LANGUAGES = (
    {"code": "fra", "name": "French"},
    {"code": "hau", "name": "Hausa"},
    {"code": "apw", "name": "Western Apache"},
    {"code": "kto", "name": "Kuot"},
    {"code": "shp", "name": "Shipibo-Conibo"},
    {"code": "amf", "name": "Hamer-Banna"},
    {"code": "mxq", "name": "Juquila Mixe"},
    {"code": "ian", "name": "Iatmul"},
)
VERSE_IDS = ("LUK 22:9", "ACT 1:7", "EPH 6:5", "1PE 2:18")
KINDS = ("human", "omit", "char_edit", "wrong_language")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _slug(verse_id: str) -> str:
    return verse_id.replace(" ", "_").replace(":", "-")


def _examples_prompt(pairs: list[dict]) -> str:
    blocks = ["Relevant approved translation examples:"]
    for index, pair in enumerate(pairs, start=1):
        blocks.append(
            f"\nExample {index}:\nSource: {pair['source']}\nTranslation: {pair['gold']}"
        )
    return "\n".join(blocks)


def _load_confirm_rows(code: str) -> list[dict]:
    path = CONFIRM / "data" / "corruptions" / f"{code}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    meta = json.loads((CONFIRM / "data" / "languages.json").read_text(encoding="utf-8"))
    by_code = {row["code"]: row for row in meta["languages"]}
    verses = json.loads((CONFIRM / "data" / "verses.json").read_text(encoding="utf-8"))
    eval_indices = {row["index"] for row in verses["verses"]}
    verse_by_id = {row["verse_id"]: row for row in verses["verses"]}
    missing = [verse_id for verse_id in VERSE_IDS if verse_id not in verse_by_id]
    if missing:
        raise SystemExit(f"Missing verses: {missing}")

    flag = from_flag(load_flag(L0003))
    units: list[dict] = []
    golds: dict[tuple[str, str], str] = {}
    rows_by_lang: dict[str, list[dict]] = {}

    for language in LANGUAGES:
        rows = _load_confirm_rows(language["code"])
        rows_by_lang[language["code"]] = rows
        for row in rows:
            golds[(language["code"], row["verse_id"])] = row["gold"]

    for lang_index, language in enumerate(LANGUAGES):
        code = language["code"]
        donor = LANGUAGES[(lang_index + 1) % len(LANGUAGES)]
        corpus_pair = CorpusPair.load(
            meta["source"]["file"], by_code[code]["target_file"], VREF
        )
        memory = ProjectMemory(
            [
                {
                    "source": corpus_pair.source_lines[index],
                    "gold": corpus_pair.target_lines[index],
                }
                for index in corpus_pair.valid_indices
                if index not in eval_indices
            ]
        )
        rng = random.Random(SEED + lang_index)
        pool = [index for index in corpus_pair.valid_indices if index not in eval_indices]
        example_indices = sorted(rng.sample(pool, EXAMPLES))
        example_pairs = [
            {
                "source": corpus_pair.source_lines[index].strip(),
                "gold": corpus_pair.target_lines[index].strip(),
            }
            for index in example_indices
        ]
        examples_prompt = _examples_prompt(example_pairs)
        by_verse: dict[str, dict[str, dict]] = defaultdict(dict)
        for row in rows_by_lang[code]:
            by_verse[row["verse_id"]][row["error_kind"]] = row

        for verse_id in VERSE_IDS:
            verse = verse_by_id[verse_id]
            omit = by_verse[verse_id].get("omit")
            typo = by_verse[verse_id].get("char_edit")
            if omit is None or typo is None:
                raise SystemExit(f"{code} {verse_id} missing omit or char_edit")
            gold = omit["gold"]
            donor_gold = golds[(donor["code"], verse_id)]
            candidates = {
                "human": gold,
                "omit": omit["gold_corrupted"],
                "char_edit": typo["gold_corrupted"],
                "wrong_language": donor_gold,
            }
            extras = {
                "human": {"replaced": None, "inserted": None},
                "omit": {"replaced": omit.get("replaced"), "inserted": omit.get("inserted")},
                "char_edit": {
                    "replaced": typo.get("replaced"),
                    "inserted": typo.get("inserted"),
                },
                "wrong_language": {
                    "replaced": gold,
                    "inserted": donor_gold,
                    "donor_language": donor["code"],
                },
            }
            for kind in KINDS:
                candidate = candidates[kind]
                should_flag = kind != "human"
                unit = {
                    "unit_id": f"{code}-{_slug(verse_id)}-{kind}",
                    "language_code": code,
                    "language_name": language["name"],
                    "target_script": "Latin",
                    "verse_id": verse_id,
                    "source_index": verse["index"],
                    "stratum": verse["stratum"],
                    "source": omit["source"],
                    "candidate": candidate,
                    "break_type": kind,
                    "should_flag": should_flag,
                    "approved_examples_prompt": examples_prompt,
                    "example_indices": example_indices,
                    "gold_for_scoring_only": gold,
                    "donor_language": extras[kind].get("donor_language"),
                    "replaced": extras[kind]["replaced"],
                    "inserted": extras[kind]["inserted"],
                }
                unit["l0003_flag"] = bool(
                    flag(
                        Item(
                            source=unit["source"],
                            text=unit["candidate"],
                            should_flag=should_flag,
                            break_type=kind,
                            examples=(),
                            corpus=memory,
                            language=code,
                            verse_id=verse_id,
                        )
                    )
                )
                units.append(unit)

    units.sort(key=lambda row: row["unit_id"])
    out = EXTRACT / "data"
    out.mkdir(parents=True, exist_ok=True)
    units_path = out / "units.jsonl"
    units_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in units),
        encoding="utf-8",
    )
    provenance = {
        "status": "frozen",
        "parent": "gold-corruption-confirm-v1",
        "parent_not_used_to_tune_l0003": True,
        "seed": SEED,
        "languages": [row["code"] for row in LANGUAGES],
        "verse_ids": list(VERSE_IDS),
        "kinds": list(KINDS),
        "units": len(units),
        "examples_per_language": EXAMPLES,
        "eval_indices_excluded_from_examples": sorted(eval_indices),
        "l0003": str(L0003.relative_to(ROOT)),
        "gold_in_units_jsonl": "scoring_only",
        "do_not_regenerate": True,
        "units_sha256": _sha256(units_path),
    }
    (EXTRACT / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: provenance[k] for k in ("units", "units_sha256", "languages")}, indent=2))


if __name__ == "__main__":
    main()
