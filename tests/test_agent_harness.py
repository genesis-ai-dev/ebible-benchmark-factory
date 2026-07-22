import json
import tempfile
import unittest
from pathlib import Path

from ebiblebench.agent_harness import (
    find_reference_leaks,
    mask_reference_duplicates,
    mask_target_lines,
    project_file_manifest,
    summarize_codex_events,
    validate_translation_payload,
)


TASKS = [
    {
        "target_index": 1,
        "line_number": 2,
        "verse_reference": "MAT 1:2",
    },
    {
        "target_index": 3,
        "line_number": 4,
        "verse_reference": "MAT 1:4",
    },
]


class AgentHarnessTests(unittest.TestCase):
    def test_masks_only_assigned_lines(self):
        masked = mask_target_lines(["a", "secret one", "c", "secret two"], TASKS)
        self.assertEqual(masked[0], "a")
        self.assertEqual(masked[2], "c")
        self.assertIn("line=2", masked[1])
        self.assertIn("line=4", masked[3])
        self.assertNotIn("secret", "\n".join(masked))

    def test_masks_duplicate_reference_occurrences(self):
        masked, indices = mask_reference_duplicates(
            ["safe", "held out", "prefix held out suffix"],
            ["held out"],
        )
        self.assertEqual(indices, [1, 2])
        self.assertNotIn("held out", "\n".join(masked))

    def test_reference_leak_audit_and_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "visible.txt").write_text("gold target", encoding="utf-8")
            (root / ".runner").mkdir()
            (root / ".runner" / "ignored.txt").write_text(
                "other reference", encoding="utf-8"
            )
            leaks = find_reference_leaks(
                root,
                {"one": "gold target", "two": "other reference"},
            )
            self.assertEqual(leaks, [{"task_id": "one", "file": "visible.txt"}])
            self.assertEqual(set(project_file_manifest(root)), {"visible.txt"})

    def test_validates_exact_translation_set(self):
        payload = {
            "translations": [
                {
                    "line_number": 4,
                    "verse_reference": "MAT 1:4",
                    "translation": "four",
                },
                {
                    "line_number": 2,
                    "verse_reference": "MAT 1:2",
                    "translation": "two",
                },
            ]
        }
        rows = validate_translation_payload(payload, TASKS)
        self.assertEqual([row["line_number"] for row in rows], [2, 4])
        broken = json.loads(json.dumps(payload))
        broken["translations"][0]["verse_reference"] = "WRONG"
        with self.assertRaises(ValueError):
            validate_translation_payload(broken, TASKS)

    def test_summarizes_trace_without_assuming_optional_fields(self):
        events = [
            {"type": "thread.started", "thread_id": "thread-1"},
            {
                "type": "item.started",
                "item": {
                    "type": "command_execution",
                    "command": "python tools/search_examples.py",
                    "status": "in_progress",
                },
            },
            {
                "type": "item.completed",
                "item": {
                    "type": "command_execution",
                    "command": "python tools/search_examples.py",
                    "status": "completed",
                },
            },
            {"type": "turn.completed", "usage": {"input_tokens": 10}},
        ]
        summary = summarize_codex_events(events)
        self.assertEqual(summary["thread_id"], "thread-1")
        self.assertEqual(summary["tool_call_count"], 1)
        self.assertEqual(summary["usage"]["input_tokens"], 10)


if __name__ == "__main__":
    unittest.main()
