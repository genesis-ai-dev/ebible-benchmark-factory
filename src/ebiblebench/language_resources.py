"""Outcome-independent resource and genealogy tables for language panels."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

FLORES200_URL = "https://github.com/facebookresearch/flores/blob/main/flores200/README.md"
GLOTTOLOG_LANGUAGES_URL = (
    "https://raw.githubusercontent.com/glottolog/glottolog-cldf/master/cldf/languages.csv"
)
WIKIMEDIA_SITEMATRIX_URL = (
    "https://meta.wikimedia.org/w/api.php?action=sitematrix&format=json&smlimit=max"
)
ISO639_3_URL = "https://iso639-3.sil.org/sites/iso639-3/files/downloads/iso-639-3.tab"

# Official FLORES-200 language codes, reduced to ISO 639-3 prefixes.
FLORES200_ISO_CODES = frozenset(
    {
        "ace", "acm", "acq", "aeb", "afr", "ajp", "aka", "als", "amh", "apc",
        "arb", "ars", "ary", "arz", "asm", "ast", "awa", "ayr", "azb", "azj",
        "bak", "bam", "ban", "bel", "bem", "ben", "bho", "bjn", "bod", "bos",
        "bug", "bul", "cat", "ceb", "ces", "cjk", "ckb", "crh", "cym", "dan",
        "deu", "dik", "dyu", "dzo", "ell", "eng", "epo", "est", "eus", "ewe",
        "fao", "fij", "fin", "fon", "fra", "fur", "fuv", "gaz", "gla", "gle",
        "glg", "grn", "guj", "hat", "hau", "heb", "hin", "hne", "hrv", "hun",
        "hye", "ibo", "ilo", "ind", "isl", "ita", "jav", "jpn", "kab", "kac",
        "kam", "kan", "kas", "kat", "kaz", "kbp", "kea", "khk", "khm", "kik",
        "kin", "kir", "kmb", "kmr", "knc", "kon", "kor", "lao", "lij", "lim",
        "lin", "lit", "lmo", "ltg", "ltz", "lua", "lug", "luo", "lus", "lvs",
        "mag", "mai", "mal", "mar", "min", "mkd", "mlt", "mni", "mos", "mri",
        "mya", "nld", "nno", "nob", "npi", "nso", "nus", "nya", "oci", "ory",
        "pag", "pan", "pap", "pbt", "pes", "plt", "pol", "por", "prs", "quy",
        "ron", "run", "rus", "sag", "san", "sat", "scn", "shn", "sin", "slk",
        "slv", "smo", "sna", "snd", "som", "sot", "spa", "srd", "srp", "ssw",
        "sun", "swe", "swh", "szl", "tam", "taq", "tat", "tel", "tgk", "tgl",
        "tha", "tir", "tpi", "tsn", "tso", "tuk", "tum", "tur", "twi", "tzm",
        "uig", "ukr", "umb", "urd", "uzn", "vec", "vie", "war", "wol", "xho",
        "ydd", "yor", "yue", "zho", "zsm", "zul",
    }
)


@dataclass(frozen=True)
class LanguageMeta:
    iso: str
    name: str
    glottocode: str
    family_id: str
    family: str
    macroarea: str
    isolate: bool
    in_flores200: bool
    has_wikipedia: bool
    wikipedia_code: str | None
    selectable: bool


def load_iso639_part1(path: str | Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            part1 = (row.get("Part1") or "").strip()
            iso = (row.get("Id") or "").strip()
            if part1 and iso:
                mapping[part1] = iso
    return mapping


def wikipedia_codes(sitematrix_path: str | Path) -> set[str]:
    payload = json.loads(Path(sitematrix_path).read_text(encoding="utf-8"))
    matrix = payload["sitematrix"]
    codes: set[str] = set()
    for key, value in matrix.items():
        if key in {"count", "specials"} or not isinstance(value, dict):
            continue
        if any(site.get("code") == "wiki" for site in value.get("site") or []):
            code = str(value.get("code") or "")
            if code:
                codes.add(code)
    return codes


def wikipedia_iso_codes(wiki_codes: set[str], part1_to_iso: dict[str, str]) -> dict[str, str]:
    iso_to_wiki: dict[str, str] = {}
    for code in wiki_codes:
        if "-" in code:
            continue
        if len(code) == 2 and code in part1_to_iso:
            iso_to_wiki[part1_to_iso[code]] = code
        elif len(code) == 3:
            iso_to_wiki[code] = code
    return iso_to_wiki


def load_glottolog(path: str | Path) -> dict[str, dict[str, str]]:
    rows: list[dict[str, str]] = []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_id = {row["ID"]: row for row in rows}
    by_iso: dict[str, dict[str, str]] = {}
    for row in rows:
        if row.get("Level") != "language" or not row.get("ISO639P3code"):
            continue
        iso = row["ISO639P3code"]
        current = by_iso.get(iso)
        if current is None or row["ID"] < current["ID"]:
            by_iso[iso] = row
    return {"by_id": by_id, "by_iso": by_iso}


def primary_macroarea(value: str) -> str:
    parts = [part.strip() for part in value.split(";") if part.strip()]
    return parts[0] if parts else "Unknown"


def build_language_index(
    *,
    glottolog_path: str | Path,
    sitematrix_path: str | Path,
    iso639_path: str | Path,
    flores_iso_codes: frozenset[str] = FLORES200_ISO_CODES,
) -> dict[str, LanguageMeta]:
    glottolog = load_glottolog(glottolog_path)
    part1_to_iso = load_iso639_part1(iso639_path)
    wiki_iso = wikipedia_iso_codes(wikipedia_codes(sitematrix_path), part1_to_iso)
    index: dict[str, LanguageMeta] = {}
    for iso, row in glottolog["by_iso"].items():
        family_id = row.get("Family_ID") or ""
        isolate = row.get("Is_Isolate") == "true" or not family_id
        if isolate:
            family_id = row["ID"]
            family = f"Isolate: {row['Name']}"
        else:
            family = glottolog["by_id"].get(family_id, {}).get("Name") or family_id
        wiki_code = wiki_iso.get(iso)
        index[iso] = LanguageMeta(
            iso=iso,
            name=row["Name"],
            glottocode=row["Glottocode"] or row["ID"],
            family_id=family_id,
            family=family,
            macroarea=primary_macroarea(row.get("Macroarea") or ""),
            isolate=isolate,
            in_flores200=iso in flores_iso_codes,
            has_wikipedia=wiki_code is not None,
            wikipedia_code=wiki_code,
            selectable=True,
        )
    return index
