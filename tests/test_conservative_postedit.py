import importlib.util
import json
import sys
from pathlib import Path


BENCHMARK = Path(__file__).resolve().parents[1] / "benchmarks" / "terra-conservative-postedit"
sys.path.insert(0, str(BENCHMARK))
SPEC = importlib.util.spec_from_file_location(
    "conservative_postedit_runner", BENCHMARK / "run_agent.py"
)
assert SPEC and SPEC.loader
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def test_postedit_evidence_enforces_keep_and_revise_behavior(tmp_path):
    tasks = [
        {"line_number": 1, "baseline_draft": "keep one"},
        {"line_number": 2, "baseline_draft": "revise me"},
        {"line_number": 3, "baseline_draft": "keep three"},
    ]
    runner = tmp_path / ".runner"
    runner.mkdir()
    evidence = {
        "tasks": [
            {"line_number": 1, "decision": "keep", "defects": [], "supporting_lines": [10], "semantic_check": "complete"},
            {"line_number": 2, "decision": "revise", "defects": ["wrong term"], "supporting_lines": [20], "semantic_check": "term checked"},
            {"line_number": 3, "decision": "keep", "defects": [], "supporting_lines": [30], "semantic_check": "complete"},
        ]
    }
    (runner / "postedit_evidence.json").write_text(json.dumps(evidence), encoding="utf-8")
    result = {
        "failure": "",
        "translations": [
            {"line_number": 1, "translated_text": "keep one"},
            {"line_number": 2, "translated_text": "revised"},
            {"line_number": 3, "translated_text": "keep three"},
        ],
    }

    assert RUNNER.evidence_record(tmp_path, tasks, result)["valid"] is True

    result["translations"][0]["translated_text"] = "changed despite keep"
    invalid = RUNNER.evidence_record(tmp_path, tasks, result)
    assert invalid["valid"] is False
    assert "contradicts" in invalid["error"]
