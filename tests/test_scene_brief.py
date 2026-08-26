import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "luna-gata-scene-brief"))

from ebiblebench.retrieval import SearchResult
from scene import (
    parse_construal,
    parse_span_reply,
    render_ambiguity_register,
    render_scene_brief,
    scene_draft_messages,
    span_messages,
)


def _example() -> SearchResult:
    return SearchResult(
        index=1,
        line_number=2,
        source="The man sat down.",
        target="dummy target",
        score=1.0,
        coverage=1.0,
    )


class SceneBriefHelpersTest(unittest.TestCase):
    def test_parse_span_reply_reads_numbered_objects(self):
        text = 'Here\n[{"i":2,"t":"beta"},{"i":1,"t":"alpha"}]\n'
        self.assertEqual(parse_span_reply(text, 2), ["alpha", "beta"])

    def test_parse_span_reply_missing_slots_stay_empty(self):
        self.assertEqual(parse_span_reply('[{"i":1,"t":"only"}]', 3), ["only", "", ""])

    def test_parse_construal_and_brief_render(self):
        parsed = parse_construal(
            """
            {"situation":"A rebuke at dinner","participants":["Jesus","Peter"],
             "tenor":"teacher to disciple","moves":["rebuke","promise"],
             "closed":true,"openQuestions":["Who is the other guest?"]}
            """
        )
        self.assertIsNotNone(parsed)
        self.assertTrue(parsed["closed"])
        brief = render_scene_brief(parsed)
        self.assertIn("A rebuke at dinner", brief)
        self.assertIn("Jesus", brief)
        self.assertEqual(
            render_ambiguity_register(parsed),
            "- [amb:1] Who is the other guest?",
        )

    def test_scene_draft_keeps_placeholders_until_runtime(self):
        messages = scene_draft_messages(
            items=[("MRK 1:1", "The beginning of the gospel")],
            examples=[_example()],
        )
        prompt = messages[0].content + messages[1].content
        self.assertIn("{{SCENE_BRIEF}}", prompt)
        self.assertIn("{{AMBIGUITY_REGISTER}}", prompt)
        self.assertIn("dummy target", prompt)
        self.assertIn("The beginning of the gospel", prompt)

    def test_span_prompt_does_not_include_a_scene_brief(self):
        messages = span_messages(
            items=[("MRK 1:1", "The beginning of the gospel")],
            examples=[_example()],
        )
        prompt = messages[0].content + messages[1].content
        self.assertNotIn("Scene brief", prompt)
        self.assertIn("The beginning of the gospel", prompt)


if __name__ == "__main__":
    unittest.main()
