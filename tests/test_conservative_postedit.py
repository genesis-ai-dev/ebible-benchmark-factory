import importlib.util
import json
import sys
from pathlib import Path

from ebiblebench.models import Completion, Message, TrialSpec


BENCHMARK = Path(__file__).resolve().parents[1] / "benchmarks" / "terra-conservative-postedit"
sys.path.insert(0, str(BENCHMARK))
SPEC = importlib.util.spec_from_file_location(
    "conservative_postedit_runner", BENCHMARK / "run_agent.py"
)
assert SPEC and SPEC.loader
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)
REVIEW_SPEC = importlib.util.spec_from_file_location(
    "conservative_postedit_review", BENCHMARK / "run_review.py"
)
assert REVIEW_SPEC and REVIEW_SPEC.loader
REVIEW = importlib.util.module_from_spec(REVIEW_SPEC)
REVIEW_SPEC.loader.exec_module(REVIEW)
ANALYZE_SPEC = importlib.util.spec_from_file_location(
    "conservative_postedit_analysis", BENCHMARK / "analyze.py"
)
assert ANALYZE_SPEC and ANALYZE_SPEC.loader
ANALYSIS = importlib.util.module_from_spec(ANALYZE_SPEC)
ANALYZE_SPEC.loader.exec_module(ANALYSIS)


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


def test_mandatory_revision_retries_only_an_unchanged_output():
    class Provider:
        def __init__(self):
            self.messages = []

        def complete(
            self,
            messages,
            *,
            model,
            temperature,
            max_tokens,
            reasoning_effort=None,
        ):
            self.messages.append(messages)
            output = "draft" if len(self.messages) == 1 else "revised draft"
            return Completion(
                text=f"<translation>{output}</translation>",
                requested_model=model,
                actual_model=model,
                prompt_tokens=10,
                completion_tokens=2,
                cost=0.01,
            )

    trial = TrialSpec(
        trial_id="forced|1",
        unit_id="1",
        arm="forced_review_terra",
        model="fake/model",
        messages=(Message("user", "Improve this draft."),),
        source_text="source",
        reference_text="reference",
        metadata={"baseline_draft": "draft"},
    )
    provider = Provider()
    result = REVIEW.MandatoryRevisionRunner(
        provider, None, workers=1, retries=1
    )._execute(trial)

    assert result.translated_text == "revised draft"
    assert len(provider.messages) == 2
    assert len(provider.messages[1]) == 3
    assert result.trial.metadata["mandatory_revision_retry_used"] is True
    assert result.completion.attempts == 2
    assert result.completion.prompt_tokens == 20
    assert result.completion.completion_tokens == 4
    assert result.completion.cost == 0.02


def test_mandatory_revision_can_apply_multiple_score_blind_corrections():
    class Provider:
        def __init__(self):
            self.calls = 0

        def complete(
            self,
            messages,
            *,
            model,
            temperature,
            max_tokens,
            reasoning_effort=None,
        ):
            self.calls += 1
            output = "draft" if self.calls < 4 else "finally revised"
            return Completion(
                text=f"<translation>{output}</translation>",
                requested_model=model,
                actual_model=model,
                cost=0.01,
            )

    trial = TrialSpec(
        trial_id="forced|2",
        unit_id="2",
        arm="forced_review_terra",
        model="fake/model",
        messages=(Message("user", "Improve this draft."),),
        source_text="source",
        reference_text="reference",
        metadata={"baseline_draft": "draft"},
    )
    provider = Provider()
    result = REVIEW.MandatoryRevisionRunner(
        provider, None, workers=1, retries=1
    )._execute(trial)

    assert result.translated_text == "finally revised"
    assert provider.calls == 4
    assert result.trial.metadata["mandatory_revision_corrective_retries"] == 3
    assert len(result.trial.metadata["copied_response_sha256"]) == 3
    assert result.completion.attempts == 4
    assert result.completion.cost == 0.04


def test_assignment_analysis_restores_copied_output_not_empty_sentinel():
    baseline = [
        {
            "unit_id": "one",
            "translated_text": "draft",
            "metrics": {"chrf": 42.0},
        }
    ]
    review = [
        {
            "unit_id": "one",
            "translated_text": "",
            "metrics": {"chrf": 0.0},
            "metadata": {"baseline_draft": "draft"},
            "completion": {
                "error": "Mandatory revision remained byte-identical after four corrective retries"
            },
        }
    ]

    restored = ANALYSIS.restore_mandatory_noncompliance(review, baseline)

    assert restored == 1
    assert review[0]["translated_text"] == "draft"
    assert review[0]["metrics"]["chrf"] == 42.0
    assert review[0]["metadata"]["analysis_assignment_noncompliance"] is True
