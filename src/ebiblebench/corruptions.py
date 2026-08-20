"""Labeled gold-target corruptions for high-variance anomaly research."""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from .alignment import IBM1LexicalAligner, lexical_tokens
from .canon import NT_BOOKS, book_code
from .corpus import CorpusPair, file_sha256, normalize_text
from .retrieval import BM25Retriever
from .sampling import stable_seed
from .traces import (
    STRATA,
    _stratum,
    load_dataset_plan,
    write_json,
    write_jsonl,
)

ERROR_KINDS = (
    "wrong_verse",
    "omit",
    "neighbor_graft",
    "name_number",
    "char_edit",
)

WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
NAME_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


@dataclass(frozen=True)
class Corruption:
    gold_corrupted: str
    error_kind: str
    alignment_ok: bool
    donor_index: int | None
    donor_verse_id: str | None
    replaced: str | None
    inserted: str | None
    details: dict[str, Any]


def word_spans(text: str) -> list[tuple[int, int, str]]:
    return [(match.start(), match.end(), match.group(0)) for match in WORD_RE.finditer(text)]


def replace_span(text: str, start: int, end: int, inserted: str) -> str:
    return text[:start] + inserted + text[end:]


def find_word_span(text: str, word: str) -> tuple[int, int, str] | None:
    folded = word.casefold()
    for start, end, token in word_spans(text):
        if token.casefold() == folded:
            return start, end, token
    return None


def token_idf(texts: Sequence[str]) -> dict[str, float]:
    document_frequency: Counter[str] = Counter()
    count = 0
    for text in texts:
        tokens = {token.casefold() for _, _, token in word_spans(text)}
        if not tokens:
            continue
        document_frequency.update(tokens)
        count += 1
    if count == 0:
        return {}
    return {
        token: math.log((count + 1) / (frequency + 1)) + 1.0
        for token, frequency in document_frequency.items()
    }


def _mid_idf_span(
    spans: Sequence[tuple[int, int, str]],
    idf: dict[str, float],
    rng: random.Random,
) -> tuple[int, int, str] | None:
    if not spans:
        return None
    ranked = sorted(spans, key=lambda span: (idf.get(span[2].casefold(), 1.0), span[2]))
    lo = max(0, len(ranked) // 4)
    hi = max(lo + 1, (3 * len(ranked)) // 4)
    return rng.choice(ranked[lo:hi])


def _neighbor(
    retriever: BM25Retriever,
    index: int,
    allowed: Sequence[int],
    rng: random.Random,
) -> int:
    hits = retriever.search_by_index(index, 1, allowed_indices=allowed)
    if hits:
        return hits[0].index
    return rng.choice(list(allowed))


def english_name_tokens(source: str) -> set[str]:
    names = set()
    for match in NAME_RE.finditer(source):
        token = match.group(0)
        if token[0].isupper() and len(token) >= 2:
            names.add(token.casefold())
    return names


def corrupt_wrong_verse(
    corpus: CorpusPair,
    index: int,
    donor_index: int,
) -> Corruption | None:
    donor = corpus.record(donor_index)
    gold = corpus.record(index).target
    if not donor.target or donor.target == gold:
        return None
    return Corruption(
        gold_corrupted=donor.target,
        error_kind="wrong_verse",
        alignment_ok=False,
        donor_index=donor.index,
        donor_verse_id=donor.verse_reference,
        replaced=gold,
        inserted=donor.target,
        details={"operator": "replace_whole_verse"},
    )


def corrupt_omit(gold: str, idf: dict[str, float], rng: random.Random) -> Corruption | None:
    spans = word_spans(gold)
    if len(spans) < 3:
        return None
    chosen = _mid_idf_span(spans, idf, rng)
    if chosen is None:
        return None
    start, end, token = chosen
    left = gold[:start].rstrip()
    right = gold[end:].lstrip()
    gap = " " if left and right else ""
    corrupted = f"{left}{gap}{right}".strip()
    if not corrupted or corrupted == gold:
        return None
    return Corruption(
        gold_corrupted=corrupted,
        error_kind="omit",
        alignment_ok=False,
        donor_index=None,
        donor_verse_id=None,
        replaced=token,
        inserted=None,
        details={"operator": "drop_token"},
    )


def corrupt_neighbor_graft(
    gold: str,
    source: str,
    neighbor_gold: str,
    neighbor_source: str,
    donor_index: int,
    donor_verse_id: str,
    aligner: IBM1LexicalAligner | None,
    idf: dict[str, float],
    rng: random.Random,
) -> Corruption | None:
    if aligner is not None:
        query_hints = aligner.hints(source)
        neighbor_hints = aligner.hints(neighbor_source)
        donor_targets = [
            hint.targets[0]
            for hint in neighbor_hints
            if find_word_span(neighbor_gold, hint.targets[0])
        ]
        rng.shuffle(donor_targets)
        for hint in query_hints:
            target = hint.targets[0]
            span = find_word_span(gold, target)
            if span is None:
                continue
            inserted = next((token for token in donor_targets if token != target), None)
            if inserted is None:
                continue
            start, end, replaced = span
            return Corruption(
                gold_corrupted=replace_span(gold, start, end, inserted),
                error_kind="neighbor_graft",
                alignment_ok=True,
                donor_index=donor_index,
                donor_verse_id=donor_verse_id,
                replaced=replaced,
                inserted=inserted,
                details={"operator": "aligned_graft", "source_token": hint.source},
            )
    host = _mid_idf_span(word_spans(gold), idf, rng)
    gold_tokens = {token.casefold() for _, _, token in word_spans(gold)}
    donors = [
        token
        for _, _, token in word_spans(neighbor_gold)
        if token.casefold() not in gold_tokens
    ]
    if host is None or not donors:
        return None
    start, end, replaced = host
    inserted = rng.choice(donors)
    corrupted = replace_span(gold, start, end, inserted)
    if corrupted == gold:
        return None
    return Corruption(
        gold_corrupted=corrupted,
        error_kind="neighbor_graft",
        alignment_ok=False,
        donor_index=donor_index,
        donor_verse_id=donor_verse_id,
        replaced=replaced,
        inserted=inserted,
        details={"operator": "unaligned_graft"},
    )


def corrupt_name_number(
    gold: str,
    source: str,
    neighbor_gold: str,
    neighbor_source: str,
    donor_index: int,
    donor_verse_id: str,
    aligner: IBM1LexicalAligner | None,
    rng: random.Random,
) -> Corruption | None:
    gold_digits = [
        span for span in word_spans(gold) if any(char.isdecimal() for char in span[2])
    ]
    donor_digits = [
        token
        for _, _, token in word_spans(neighbor_gold)
        if any(char.isdecimal() for char in token)
    ]
    if gold_digits and donor_digits:
        start, end, replaced = rng.choice(gold_digits)
        inserted = rng.choice(donor_digits)
        if inserted != replaced:
            return Corruption(
                gold_corrupted=replace_span(gold, start, end, inserted),
                error_kind="name_number",
                alignment_ok=False,
                donor_index=donor_index,
                donor_verse_id=donor_verse_id,
                replaced=replaced,
                inserted=inserted,
                details={"operator": "swap_number"},
            )
    if aligner is None:
        return None
    names = english_name_tokens(source)
    neighbor_names = english_name_tokens(neighbor_source)
    query_map = {
        hint.source: hint.targets[0]
        for hint in aligner.hints(source)
        if hint.source in names
    }
    donor_map = {
        hint.source: hint.targets[0]
        for hint in aligner.hints(neighbor_source)
        if hint.source in neighbor_names
    }
    for source_token, target in query_map.items():
        span = find_word_span(gold, target)
        if span is None:
            continue
        inserted = next(
            (
                token
                for other, token in donor_map.items()
                if other != source_token and token != target and find_word_span(neighbor_gold, token)
            ),
            None,
        )
        if inserted is None:
            continue
        start, end, replaced = span
        return Corruption(
            gold_corrupted=replace_span(gold, start, end, inserted),
            error_kind="name_number",
            alignment_ok=True,
            donor_index=donor_index,
            donor_verse_id=donor_verse_id,
            replaced=replaced,
            inserted=inserted,
            details={"operator": "swap_aligned_name", "source_token": source_token},
        )
    return None


def corrupt_char_edit(gold: str, rng: random.Random) -> Corruption | None:
    spans = [
        span
        for span in word_spans(gold)
        if any(char.isalpha() for char in span[2])
    ]
    if not spans:
        return None
    start, end, token = rng.choice(spans)
    letters = [char for char in gold if char.isalpha()]
    if not letters:
        return None
    alpha_positions = [index for index, char in enumerate(token) if char.isalpha()]
    if not alpha_positions:
        return None
    kinds = ["substitute", "insert"]
    if len(alpha_positions) >= 2:
        kinds.append("delete")
    kind = rng.choice(kinds)
    if kind == "delete":
        pos = rng.choice(alpha_positions)
        edited = token[:pos] + token[pos + 1 :]
        details = {"operator": "delete_char", "offset": pos}
    elif kind == "insert":
        pos = rng.randrange(len(token) + 1)
        inserted_char = rng.choice(letters)
        edited = token[:pos] + inserted_char + token[pos:]
        details = {"operator": "insert_char", "offset": pos, "char": inserted_char}
    else:
        pos = rng.choice(alpha_positions)
        choices = [char for char in letters if char.casefold() != token[pos].casefold()]
        if not choices:
            return None
        inserted_char = rng.choice(choices)
        edited = token[:pos] + inserted_char + token[pos + 1 :]
        details = {"operator": "substitute_char", "offset": pos, "char": inserted_char}
    if not edited or edited == token:
        return None
    return Corruption(
        gold_corrupted=replace_span(gold, start, end, edited),
        error_kind="char_edit",
        alignment_ok=False,
        donor_index=None,
        donor_verse_id=None,
        replaced=token,
        inserted=edited,
        details=details,
    )


def _fit_aligner(corpus: CorpusPair, donor: Sequence[int], seed: int, cap: int) -> IBM1LexicalAligner | None:
    if len(donor) < 8:
        return None
    if len(donor) > cap:
        chosen = sorted(random.Random(seed).sample(list(donor), cap))
    else:
        chosen = list(donor)
    bitext = [
        (corpus.source_lines[index], corpus.target_lines[index])
        for index in chosen
    ]
    return IBM1LexicalAligner.fit(bitext, iterations=5)


def _excluded_verse_ids(plan: dict, dataset_root: Path) -> set[str]:
    sampling = plan["sampling"]
    exclude = set(sampling.get("exclude_verse_ids") or [])
    for raw in sampling.get("exclude_verse_files") or []:
        path = Path(raw)
        if not path.is_absolute():
            path = dataset_root / path
        payload = json.loads(path.read_text(encoding="utf-8"))
        exclude.update(verse["verse_id"] for verse in payload.get("verses") or [])
    return exclude


def _sample_verses(
    plan: dict, corpora: list[tuple[dict, CorpusPair]], dataset_root: Path | None = None
) -> list[dict]:
    sampling = plan["sampling"]
    minimum_words = int(sampling["minimum_source_words"])
    restrict_nt = bool(sampling.get("restrict_to_nt", True))
    common = set.intersection(*(set(corpus.valid_indices) for _, corpus in corpora))
    source_corpus = corpora[0][1]
    exclude = _excluded_verse_ids(plan, dataset_root or Path("."))
    eligible = []
    for index in sorted(common):
        reference = source_corpus.verse_references[index]
        if reference in exclude:
            continue
        if restrict_nt and book_code(reference) not in NT_BOOKS:
            continue
        if len(normalize_text(source_corpus.source_lines[index]).split()) < minimum_words:
            continue
        eligible.append(index)
    seed = int(sampling["seed"])
    strata = sampling.get("strata")
    if strata:
        by_stratum: dict[str, list[int]] = defaultdict(list)
        for index in eligible:
            name = _stratum(source_corpus.verse_references[index])
            if name:
                by_stratum[name].append(index)
        selected: list[int] = []
        for name, count in strata.items():
            pool = by_stratum[name]
            if len(pool) < count:
                raise ValueError(f"Stratum {name} has {len(pool)} verses; need {count}")
            selected.extend(random.Random(stable_seed(seed, name)).sample(pool, count))
    else:
        size = int(sampling["sample_size"])
        if len(eligible) < size:
            raise ValueError(f"Only {len(eligible)} shared verses; need {size}")
        selected = random.Random(seed).sample(eligible, size)
    rows = []
    for index in selected:
        record = source_corpus.record(index)
        rows.append(
            {
                "index": index,
                "verse_id": record.verse_reference,
                "stratum": _stratum(record.verse_reference),
                "source": record.source,
            }
        )
    return rows


def _row(language: str, verse: dict, gold: str, corruption: Corruption) -> dict[str, Any]:
    return {
        "language": language,
        "index": verse["index"],
        "verse_id": verse["verse_id"],
        "source": verse["source"],
        "gold": gold,
        "gold_corrupted": corruption.gold_corrupted,
        "error_kind": corruption.error_kind,
        "alignment_ok": corruption.alignment_ok,
        "donor_index": corruption.donor_index,
        "donor_verse_id": corruption.donor_verse_id,
        "replaced": corruption.replaced,
        "inserted": corruption.inserted,
        "details": corruption.details,
    }


def generate_corruptions(dataset: str | Path, *, force: bool = False) -> dict[str, Any]:
    root = Path(dataset).expanduser().resolve()
    plan = load_dataset_plan(root)
    out_dir = root / "data" / "corruptions"
    if out_dir.exists() and any(out_dir.glob("*.jsonl")) and not force:
        raise FileExistsError(f"Corruptions already exist: {out_dir}")

    source = Path(plan["source"]["file"])
    references = Path(plan["source"]["verse_reference_file"])
    corpora: list[tuple[dict, CorpusPair]] = []
    language_rows = []
    for language in plan["languages"]:
        target = Path(language["target_file"])
        corpus = CorpusPair.load(source, target, references)
        corpora.append((language, corpus))
        language_rows.append(
            {
                **language,
                "target_file": str(target),
                "valid_pair_count": corpus.valid_pair_count,
                "source_sha256": file_sha256(source),
                "target_sha256": file_sha256(target),
            }
        )

    verses = _sample_verses(plan, corpora, root)
    eval_indices = {verse["index"] for verse in verses}
    aligner_cap = int(plan.get("corruption", {}).get("aligner_sentence_cap", 1600))
    kinds = tuple(plan.get("corruption", {}).get("error_kinds", ERROR_KINDS))
    skipped: Counter[str] = Counter()
    kind_counts: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()

    write_json(
        root / "data" / "languages.json",
        {
            "source": {
                "iso": plan["source"]["iso"],
                "file": str(source),
                "sha256": file_sha256(source),
            },
            "languages": language_rows,
        },
    )
    write_json(
        root / "data" / "verses.json",
        {
            "seed": int(plan["sampling"]["seed"]),
            "verse_count": len(verses),
            "verses": verses,
        },
    )

    for language, corpus in corpora:
        donor = [
            index
            for index in corpus.valid_indices
            if index not in eval_indices
            and (
                not plan["sampling"].get("restrict_to_nt", True)
                or book_code(corpus.verse_references[index]) in NT_BOOKS
            )
        ]
        if len(donor) < 2:
            raise ValueError(f"{language['code']} has too few donor verses")
        retriever = BM25Retriever(corpus)
        idf = token_idf(corpus.target_lines[index] for index in donor)
        aligner = _fit_aligner(
            corpus, donor, stable_seed(plan["sampling"]["seed"], language["code"]), aligner_cap
        )
        rows = []
        for verse in verses:
            gold = corpus.record(verse["index"]).target
            source_text = corpus.record(verse["index"]).source
            rng_neighbor = random.Random(
                stable_seed(plan["sampling"]["seed"], language["code"], verse["index"], "donor")
            )
            donor_index = _neighbor(retriever, verse["index"], donor, rng_neighbor)
            donor_record = corpus.record(donor_index)
            operators: dict[str, Callable[[], Corruption | None]] = {
                "wrong_verse": lambda: corrupt_wrong_verse(corpus, verse["index"], donor_index),
                "omit": lambda: corrupt_omit(
                    gold,
                    idf,
                    random.Random(stable_seed(plan["sampling"]["seed"], language["code"], verse["index"], "omit")),
                ),
                "neighbor_graft": lambda: corrupt_neighbor_graft(
                    gold,
                    source_text,
                    donor_record.target,
                    donor_record.source,
                    donor_index,
                    donor_record.verse_reference,
                    aligner,
                    idf,
                    random.Random(
                        stable_seed(plan["sampling"]["seed"], language["code"], verse["index"], "graft")
                    ),
                ),
                "name_number": lambda: corrupt_name_number(
                    gold,
                    source_text,
                    donor_record.target,
                    donor_record.source,
                    donor_index,
                    donor_record.verse_reference,
                    aligner,
                    random.Random(
                        stable_seed(plan["sampling"]["seed"], language["code"], verse["index"], "name")
                    ),
                ),
                "char_edit": lambda: corrupt_char_edit(
                    gold,
                    random.Random(
                        stable_seed(plan["sampling"]["seed"], language["code"], verse["index"], "char")
                    ),
                ),
            }
            for kind in kinds:
                corruption = operators[kind]()
                if corruption is None:
                    skipped[kind] += 1
                    continue
                rows.append(_row(language["code"], verse, gold, corruption))
                kind_counts[kind] += 1
                language_counts[language["code"]] += 1
        write_jsonl(out_dir / f"{language['code']}.jsonl", rows)

    summary = {
        "languages": [row["code"] for row in language_rows],
        "verse_count": len(verses),
        "row_count": int(sum(kind_counts.values())),
        "error_kinds": dict(kind_counts),
        "skipped": dict(skipped),
        "rows_per_language": dict(language_counts),
    }
    write_json(root / "data" / "summary.json", summary)
    return summary
