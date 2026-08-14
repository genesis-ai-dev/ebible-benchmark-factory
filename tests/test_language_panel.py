import tempfile
import unittest
from pathlib import Path

from ebiblebench.canon import NT_BOOKS
from ebiblebench.coverage import EditionCoverage, scan_edition
from ebiblebench.language_panel import build_panel, choose_high_resource, select_sparse
from ebiblebench.language_resources import LanguageMeta


def coverage(
    iso: str,
    *,
    filename: str | None = None,
    nt_valid: int = 7957,
    nt_books: int = 27,
    script: str = "Latin",
    aligned: bool = True,
) -> EditionCoverage:
    return EditionCoverage(
        iso=iso,
        filename=filename or f"{iso}-{iso}.txt",
        nt_valid=nt_valid,
        nt_total=7957,
        nt_books=nt_books,
        ot_valid=0,
        ot_total=23213,
        valid_total=nt_valid,
        line_count=41899,
        script=script,
        aligned=aligned,
    )


def meta(
    iso: str,
    *,
    family: str,
    macroarea: str,
    flores: bool = False,
    wikipedia: bool = False,
    name: str | None = None,
) -> LanguageMeta:
    return LanguageMeta(
        iso=iso,
        name=name or iso.upper(),
        glottocode=f"{iso}0001",
        family_id=family.lower().replace(" ", ""),
        family=family,
        macroarea=macroarea,
        isolate=False,
        in_flores200=flores,
        has_wikipedia=wikipedia,
        wikipedia_code=iso if wikipedia else None,
        selectable=True,
    )


class CoverageTests(unittest.TestCase):
    def test_complete_nt_requires_all_books_and_threshold(self):
        books = list(NT_BOOKS) + ["GEN"]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "aaa-aaa.txt"
            lines = ["verse"] * 27 + [""]
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            row = scan_edition(path, books, nt_total=27, ot_total=1)
        self.assertTrue(row.complete_nt)
        self.assertEqual(row.nt_books, 27)
        self.assertEqual(row.script, "Latin")


class PanelSelectionTests(unittest.TestCase):
    def test_hindi_falls_back_to_urdu(self):
        complete = {"deu": coverage("deu"), "spa": coverage("spa"), "urd": coverage("urd")}
        self.assertEqual(choose_high_resource(complete), ("deu", "spa", "urd"))

    def test_english_and_resourced_languages_are_not_sparse(self):
        editions = {
            "eng": coverage("eng"),
            "deu": coverage("deu"),
            "spa": coverage("spa"),
            "hin": coverage("hin", script="Devanagari"),
            "aaa": coverage("aaa"),
            "bbb": coverage("bbb", script="Syriac"),
            "ccc": coverage("ccc", nt_valid=1000, nt_books=10),
            "swh": coverage("swh"),
        }
        index = {
            "eng": meta("eng", family="Indo-European", macroarea="Eurasia", flores=True, wikipedia=True),
            "deu": meta("deu", family="Indo-European", macroarea="Eurasia", flores=True, wikipedia=True),
            "spa": meta("spa", family="Indo-European", macroarea="Eurasia", flores=True, wikipedia=True),
            "hin": meta("hin", family="Indo-European", macroarea="Eurasia", flores=True, wikipedia=True),
            "aaa": meta("aaa", family="Atlantic-Congo", macroarea="Africa"),
            "bbb": meta("bbb", family="Afro-Asiatic", macroarea="Eurasia"),
            "ccc": meta("ccc", family="Mayan", macroarea="North America"),
            "swh": meta("swh", family="Atlantic-Congo", macroarea="Africa", flores=True, wikipedia=True),
        }
        built = build_panel(editions, index, sparse_target=2)
        codes = [row["code"] for row in built["selected"]]
        self.assertEqual(codes[:3], ["deu", "spa", "hin"])
        self.assertNotIn("eng", codes)
        self.assertNotIn("swh", codes)
        self.assertNotIn("ccc", codes)
        self.assertEqual(set(codes[3:]), {"aaa", "bbb"})

    def test_bookkeeping_families_are_not_sparse_candidates(self):
        editions = {
            "deu": coverage("deu"),
            "spa": coverage("spa"),
            "hin": coverage("hin", script="Devanagari"),
            "aaa": coverage("aaa"),
            "cth": coverage("cth"),
        }
        index = {
            "deu": meta("deu", family="Indo-European", macroarea="Eurasia", flores=True, wikipedia=True),
            "spa": meta("spa", family="Indo-European", macroarea="Eurasia", flores=True, wikipedia=True),
            "hin": meta("hin", family="Indo-European", macroarea="Eurasia", flores=True, wikipedia=True),
            "aaa": meta("aaa", family="Atlantic-Congo", macroarea="Africa"),
            "cth": meta("cth", family="Bookkeeping", macroarea="Eurasia"),
        }
        built = build_panel(editions, index, sparse_target=2)
        codes = [row["code"] for row in built["selected"]]
        self.assertIn("aaa", codes)
        self.assertNotIn("cth", codes)

    def test_one_language_per_family_and_macroarea_first(self):
        candidates = [
            (coverage("weak", nt_valid=7200), meta("weak", family="Mayan", macroarea="North America")),
            (coverage("strong", nt_valid=7957), meta("strong", family="Mayan", macroarea="North America")),
            (coverage("afr", nt_valid=7900), meta("afr", family="Atlantic-Congo", macroarea="Africa")),
            (coverage("pap", nt_valid=7800, script="Odia"), meta("pap", family="Yareban", macroarea="Papunesia")),
        ]
        selected = select_sparse(candidates, target=3)
        codes = [row[0].iso for row in selected]
        reasons = {row[0].iso: row[2] for row in selected}
        self.assertEqual(set(codes), {"strong", "afr", "pap"})
        self.assertNotIn("weak", codes)
        self.assertEqual(reasons["afr"], "macroarea_coverage")
        self.assertEqual(reasons["pap"], "macroarea_coverage")
        self.assertEqual(reasons["strong"], "macroarea_coverage")


if __name__ == "__main__":
    unittest.main()
