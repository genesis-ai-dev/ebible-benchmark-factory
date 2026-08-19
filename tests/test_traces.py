import json
import tempfile
import unittest
from pathlib import Path

from ebiblebench.providers import FunctionProvider
from ebiblebench.traces import (
    available_indices,
    generate_traces,
    gold_row,
    planned_calls,
    redacted_from_pool,
)


class TraceContractTests(unittest.TestCase):
    def test_gold_row_keeps_source_and_gold_separate(self):
        row = gold_row(
            language="deu",
            index=1,
            verse_id="MAT 1:1",
            source="In the beginning",
            gold="Am Anfang",
        )
        self.assertEqual(row["source"], "In the beginning")
        self.assertEqual(row["gold"], "Am Anfang")
        self.assertNotIn("output", row)

    def test_zero_keep_is_rejected(self):
        with self.assertRaises(ValueError):
            available_indices(
                list(range(20)),
                keep_fraction=0.0,
                seed=1,
                language="aii",
                target_index=3,
                minimum=10,
            )

    def test_full_keep_keeps_the_whole_pool(self):
        pool = list(range(20))
        available = available_indices(
            pool, keep_fraction=1.0, seed=1, language="aii", target_index=3, minimum=10
        )
        self.assertEqual(available, pool)

    def test_partial_keep_is_deterministic_and_large_enough_for_ten_shot(self):
        pool = list(range(40))
        first = available_indices(
            pool, keep_fraction=0.25, seed=7, language="sus", target_index=9, minimum=10
        )
        second = available_indices(
            pool, keep_fraction=0.25, seed=7, language="sus", target_index=9, minimum=10
        )
        self.assertEqual(first, second)
        self.assertEqual(len(first), 10)
        self.assertTrue(set(first).issubset(pool))

    def test_redacted_cells_are_the_pool_minus_available(self):
        pool = list(range(10))
        available = [1, 4, 7]
        self.assertEqual(redacted_from_pool(pool, available), [0, 2, 3, 5, 6, 8, 9])

    def test_planned_calls_match_the_frozen_v1_budget(self):
        plan = {
            "languages": [{}, {}, {}],
            "sampling": {"sample_size": 40},
            "generation": {"keep_fractions": [0.25, 0.5, 0.75, 1.0]},
        }
        self.assertEqual(planned_calls(plan), 480)

    def test_generate_refuses_paid_calls_without_yes(self):
        root = Path(__file__).resolve().parents[1] / "benchmark-data" / "low-resource-traces-v1"
        with self.assertRaises(ValueError):
            generate_traces(root, yes=False, dry_run=False)

    def test_dry_run_does_not_write_traces(self):
        root = Path(__file__).resolve().parents[1] / "benchmark-data" / "low-resource-traces-v1"
        result = generate_traces(root, dry_run=True)
        self.assertEqual(result["planned_api_calls"], 480)
        self.assertFalse(result["wrote"])

    def test_generate_is_resumable_and_uses_injected_provider(self):
        fixtures = Path(__file__).parent / "fixtures"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data" / "gold").mkdir(parents=True)
            (root / "plan.yaml").write_text(
                "\n".join(
                    [
                        "name: fixture-traces",
                        "source:",
                        f"  file: {fixtures / 'source.txt'}",
                        f"  verse_reference_file: {fixtures / 'vref.txt'}",
                        "languages:",
                        "  - code: tst",
                        "    name: Test",
                        f"    target_file: {fixtures / 'target.txt'}",
                        "sampling:",
                        "  sample_size: 1",
                        "  seed: 7",
                        "generation:",
                        "  keep_fractions: [1.0]",
                        "  retrieved_examples: 3",
                        "  model: function/test",
                        "  reasoning_effort: none",
                        "  temperature: null",
                        "  max_tokens: 32",
                        "  workers: 1",
                        "  retries: 1",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (root / "data" / "verses.json").write_text(
                json.dumps(
                    {
                        "seed": 7,
                        "verses": [
                            {
                                "index": 0,
                                "verse_id": "TST 1:1",
                                "stratum": "gospels",
                                "source": "In the beginning God made the sky and land.",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (root / "data" / "gold" / "tst.jsonl").write_text(
                json.dumps(
                    {
                        "language": "tst",
                        "index": 0,
                        "verse_id": "TST 1:1",
                        "source": "In the beginning God made the sky and land.",
                        "gold": "fixture gold",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            provider = FunctionProvider(
                lambda messages, model: "<translation>draft</translation>"
            )
            first = generate_traces(root, yes=True, provider=provider)
            self.assertEqual(first["new_calls"], 1)
            second = generate_traces(root, yes=True, provider=provider)
            self.assertEqual(second["new_calls"], 0)
            traces = (root / "data" / "traces" / "tst.jsonl").read_text(encoding="utf-8")
            row = json.loads(traces.splitlines()[0])
            self.assertEqual(row["gold"], "fixture gold")
            generation = row["generations"][0]
            self.assertEqual(generation["output"], "draft")
            self.assertEqual(generation["keep_fraction"], 1.0)
            self.assertNotIn(0, generation["example_indices"])
            self.assertEqual(generation["redacted_indices"], [])
            self.assertEqual(len(generation["examples"]), 3)
            self.assertEqual(
                generation["example_indices"],
                [example["index"] for example in generation["examples"]],
            )
            first_example = generation["examples"][0]
            self.assertIn("source", first_example)
            self.assertIn("gold", first_example)
            self.assertIn("verse_id", first_example)
