from pathlib import Path
import unittest

from ebiblebench.corpus import CorpusPair
from ebiblebench.retrieval import BM25Retriever, BranchingBM25, RandomRetriever
from ebiblebench.sampling import (
    sample_approved_pool,
    sample_evaluation_indices,
    sample_passage_windows,
)


FIXTURES = Path(__file__).parent / "fixtures"


class CorpusRetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = CorpusPair.load(
            FIXTURES / "source.txt",
            FIXTURES / "target.txt",
            FIXTURES / "vref.txt",
        )

    def test_loads_aligned_corpus(self):
        self.assertEqual(self.corpus.line_count, 30)
        self.assertEqual(self.corpus.valid_pair_count, 30)
        self.assertEqual(self.corpus.record(0).line_number, 1)
        self.assertEqual(len(self.corpus.hashes()["source_sha256"]), 64)

    def test_retrievers_respect_allowed_pool_and_exclusion(self):
        allowed = {1, 6, 7, 9, 24}
        for retriever in (
            BM25Retriever(self.corpus),
            BranchingBM25(self.corpus),
            RandomRetriever(self.corpus, seed=3),
        ):
            rows = retriever.search_by_index(0, 3, allowed_indices=allowed)
            self.assertEqual(len(rows), 3)
            self.assertTrue({row.index for row in rows}.issubset(allowed))
            self.assertNotIn(0, {row.index for row in rows})

    def test_sampling_is_deterministic_and_disjoint(self):
        pool_a = sample_approved_pool(self.corpus, 8, 11)
        pool_b = sample_approved_pool(self.corpus, 8, 11)
        self.assertEqual(pool_a, pool_b)
        evaluation = sample_evaluation_indices(
            self.corpus, 5, 12, excluded_indices=pool_a
        )
        self.assertFalse(set(evaluation).intersection(pool_a))

    def test_passage_windows_stay_in_chapter_and_do_not_overlap(self):
        windows = sample_passage_windows(self.corpus, 3, 2, 19)
        used = set()
        for window in windows:
            indices = {*window.history_indices, window.target_index}
            self.assertFalse(used.intersection(indices))
            used.update(indices)
            references = {self.corpus.verse_references[index].split(":")[0] for index in indices}
            self.assertEqual(len(references), 1)


if __name__ == "__main__":
    unittest.main()
