"""Deterministic NT-complete language-panel selection."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from .corpus import file_sha256
from .coverage import EditionCoverage, scan_corpus
from .language_resources import (
    FLORES200_ISO_CODES,
    FLORES200_URL,
    GLOTTOLOG_LANGUAGES_URL,
    ISO639_3_URL,
    WIKIMEDIA_SITEMATRIX_URL,
    LanguageMeta,
    build_language_index,
)

PANEL_NAME = "english-nt-complete-v1"
SOURCE_ISO = "eng"
SOURCE_FILENAME = "eng-engULB.txt"
HIGH_RESOURCE_PREFERRED = ("deu", "spa", "hin")
INDIC_ALTERNATE = "urd"
SPARSE_TARGET = 15
NT_FRACTION_MINIMUM = 0.90
NON_GENEALOGICAL_FAMILIES = frozenset(
    {
        "Bookkeeping",
        "Unattested",
        "Unclassifiable",
        "Speech Register",
        "Mixed Language",
        "Artificial Language",
        "Sign Language",
    }
)


@dataclass(frozen=True)
class PanelLanguage:
    code: str
    name: str
    role: str
    reason: str
    family: str
    family_id: str
    macroarea: str
    script: str
    glottocode: str
    target_file: str
    nt_valid: int
    nt_total: int
    nt_fraction: float
    nt_books: int
    ot_valid: int
    valid_total: int
    in_flores200: bool
    has_wikipedia: bool
    wikipedia_code: str | None


def _row(
    coverage: EditionCoverage,
    meta: LanguageMeta,
    *,
    role: str,
    reason: str,
) -> PanelLanguage:
    return PanelLanguage(
        code=coverage.iso,
        name=meta.name,
        role=role,
        reason=reason,
        family=meta.family,
        family_id=meta.family_id,
        macroarea=meta.macroarea,
        script=coverage.script,
        glottocode=meta.glottocode,
        target_file=coverage.filename,
        nt_valid=coverage.nt_valid,
        nt_total=coverage.nt_total,
        nt_fraction=round(coverage.nt_fraction, 4),
        nt_books=coverage.nt_books,
        ot_valid=coverage.ot_valid,
        valid_total=coverage.valid_total,
        in_flores200=meta.in_flores200,
        has_wikipedia=meta.has_wikipedia,
        wikipedia_code=meta.wikipedia_code,
    )


def _best_key(coverage: EditionCoverage) -> tuple:
    return (coverage.nt_valid, coverage.valid_total, coverage.filename)


def choose_high_resource(complete: dict[str, EditionCoverage]) -> tuple[str, ...]:
    chosen = []
    for iso in HIGH_RESOURCE_PREFERRED:
        if iso == "hin" and iso not in complete:
            if INDIC_ALTERNATE not in complete:
                raise ValueError("Neither Hindi nor Urdu has a complete NT edition")
            chosen.append(INDIC_ALTERNATE)
            continue
        if iso not in complete:
            raise ValueError(f"Forced high-resource language {iso} is not NT-complete")
        chosen.append(iso)
    return tuple(chosen)


def select_sparse(
    candidates: list[tuple[EditionCoverage, LanguageMeta]],
    *,
    target: int = SPARSE_TARGET,
) -> list[tuple[EditionCoverage, LanguageMeta, str]]:
    by_family: dict[str, tuple[EditionCoverage, LanguageMeta]] = {}
    for coverage, meta in candidates:
        current = by_family.get(meta.family_id)
        if current is None or _best_key(coverage) > _best_key(current[0]):
            by_family[meta.family_id] = (coverage, meta)
    pool = list(by_family.values())
    selected: list[tuple[EditionCoverage, LanguageMeta, str]] = []
    used_families: set[str] = set()
    used_macroareas: set[str] = set()
    used_scripts: set[str] = set()

    def take(row: tuple[EditionCoverage, LanguageMeta], reason: str) -> None:
        coverage, meta = row
        selected.append((coverage, meta, reason))
        used_families.add(meta.family_id)
        used_macroareas.add(meta.macroarea)
        used_scripts.add(coverage.script)

    remaining = pool
    for macroarea in sorted({meta.macroarea for _, meta in remaining}):
        options = [row for row in remaining if row[1].macroarea == macroarea]
        take(max(options, key=lambda row: _best_key(row[0])), "macroarea_coverage")
    remaining = [row for row in remaining if row[1].family_id not in used_families]
    while remaining and len(selected) < target:
        novel = [row for row in remaining if row[0].script not in used_scripts]
        if not novel:
            break
        take(max(novel, key=lambda row: _best_key(row[0])), "script_diversity")
        remaining = [row for row in remaining if row[1].family_id not in used_families]
    remaining = [row for row in remaining if row[1].family_id not in used_families]
    while remaining and len(selected) < target:
        area_counts = {meta.macroarea: 0 for _, meta in remaining}
        for _, meta, _ in selected:
            area_counts[meta.macroarea] = area_counts.get(meta.macroarea, 0) + 1
        lowest = min(area_counts[row[1].macroarea] for row in remaining)
        options = [row for row in remaining if area_counts[row[1].macroarea] == lowest]
        take(max(options, key=lambda row: _best_key(row[0])), "macroarea_balance")
        remaining = [row for row in remaining if row[1].family_id not in used_families]
    return selected


def build_panel(
    editions: dict[str, EditionCoverage],
    index: dict[str, LanguageMeta],
    *,
    source_iso: str = SOURCE_ISO,
    sparse_target: int = SPARSE_TARGET,
) -> dict:
    complete = {
        iso: coverage
        for iso, coverage in editions.items()
        if coverage.complete_nt and iso != source_iso
    }
    high_isos = choose_high_resource(complete)
    sparse_candidates = []
    eligible = []
    for iso, coverage in sorted(complete.items()):
        meta = index.get(iso)
        if meta is None:
            continue
        sparse = not meta.in_flores200 and not meta.has_wikipedia
        eligible.append(
            {
                **asdict(
                    _row(
                        coverage,
                        meta,
                        role="high" if iso in high_isos else "sparse" if sparse else "other",
                        reason="eligible",
                    )
                ),
                "sparse_eligible": sparse and iso not in high_isos,
            }
        )
        if sparse and iso not in high_isos and meta.family not in NON_GENEALOGICAL_FAMILIES:
            sparse_candidates.append((coverage, meta))
    selected = [
        _row(complete[iso], index[iso], role="high", reason="forced_high_resource")
        for iso in high_isos
    ]
    selected.extend(
        _row(coverage, meta, role="sparse", reason=reason)
        for coverage, meta, reason in select_sparse(
            sparse_candidates, target=sparse_target
        )
    )
    return {
        "high_resource_isos": list(high_isos),
        "eligible": eligible,
        "selected": [asdict(row) for row in selected],
        "counts": {
            "complete_nt": len(complete),
            "glottolog_complete": len(eligible),
            "sparse_eligible": len(sparse_candidates),
            "selected": len(selected),
            "selected_sparse": sum(row.role == "sparse" for row in selected),
            "selected_high": sum(row.role == "high" for row in selected),
        },
    }


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def select_and_write(
    corpus_dir: str | Path,
    output_dir: str | Path,
    *,
    glottolog_path: str | Path,
    sitematrix_path: str | Path,
    iso639_path: str | Path,
    source_iso: str = SOURCE_ISO,
    source_filename: str = SOURCE_FILENAME,
) -> dict:
    corpus = Path(corpus_dir).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Panel directory already exists: {output}")
    source = corpus / source_filename
    if not source.exists():
        raise FileNotFoundError(f"English source file is missing: {source}")
    _, editions = scan_corpus(corpus)
    index = build_language_index(
        glottolog_path=glottolog_path,
        sitematrix_path=sitematrix_path,
        iso639_path=iso639_path,
    )
    built = build_panel(editions, index, source_iso=source_iso)
    external = output / "external"
    copies = {
        "glottolog-languages.csv": Path(glottolog_path),
        "sitematrix.json": Path(sitematrix_path),
        "iso-639-3.tab": Path(iso639_path),
    }
    external.mkdir(parents=True)
    identities = {}
    for name, path in copies.items():
        destination = external / name
        shutil.copy2(path, destination)
        identities[name] = {"path": str(destination), "sha256": file_sha256(destination)}
    write_json(external / "flores200_iso_codes.json", sorted(FLORES200_ISO_CODES))
    identities["flores200_iso_codes.json"] = {
        "path": str(external / "flores200_iso_codes.json"),
        "sha256": file_sha256(external / "flores200_iso_codes.json"),
    }
    selected = {
        "name": PANEL_NAME,
        "source": {"iso": source_iso, "file": source_filename, "sha256": file_sha256(source)},
        "selection_rule": {
            "completeness": (
                f"Best eBible edition per ISO, Protestant NT >= {NT_FRACTION_MINIMUM:.0%} "
                "valid verses, all 27 NT books present. OT is recorded, not required."
            ),
            "low_resource": (
                "Absent from FLORES-200 and no dedicated Wikipedia edition in the "
                "Wikimedia site matrix. eBible verse count is not a resource measure."
            ),
            "high_resource": (
                "At most three forced anchors: German, Spanish, and Hindi "
                "(Urdu if Hindi is incomplete). These do not consume a family slot."
            ),
            "diversity": (
                "One sparse language per genealogical Glottolog family. Exclude "
                "Bookkeeping and other non-genealogical trees. First cover every "
                "available macroarea, then new scripts, then add remaining families "
                f"from the least-represented macroarea up to {SPARSE_TARGET}."
            ),
            "source": "English, using the named ULB edition as the aligned source.",
        },
        "languages": built["selected"],
        "counts": built["counts"],
    }
    eligible = {
        "name": PANEL_NAME,
        "complete_nt_languages": built["eligible"],
        "counts": built["counts"],
    }
    provenance = {
        "status": "frozen before any model calls",
        "panel": PANEL_NAME,
        "corpus_dir": str(corpus),
        "source_file": str(source),
        "source_sha256": file_sha256(source),
        "vref_sha256": file_sha256(corpus / "vref.txt"),
        "external": identities,
        "sources": {
            "flores200": FLORES200_URL,
            "glottolog": GLOTTOLOG_LANGUAGES_URL,
            "wikimedia_sitematrix": WIKIMEDIA_SITEMATRIX_URL,
            "iso639_3": ISO639_3_URL,
        },
        "high_resource_isos": built["high_resource_isos"],
        "counts": built["counts"],
    }
    write_json(output / "selected.json", selected)
    write_json(output / "eligible.json", eligible)
    write_json(output / "provenance.json", provenance)
    return selected
