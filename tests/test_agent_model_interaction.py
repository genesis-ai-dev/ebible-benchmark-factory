import importlib.util
from pathlib import Path


ANALYZE_PATH = (
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "luna-prompt-vs-agent-confirmation"
    / "analyze_model_interaction.py"
)
SPEC = importlib.util.spec_from_file_location("agent_model_interaction", ANALYZE_PATH)
assert SPEC and SPEC.loader
ANALYSIS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYSIS)


def analysis_rows(raw_scores, agent_scores, agent_order=(2, 0, 1)):
    rows = []
    for index, score in enumerate(raw_scores):
        rows.append(
            {
                "unit_id": f"x|line-{index}",
                "arm": "raw",
                "metrics": {"chrf": score},
                "metadata": {"language_code": "x"},
            }
        )
    for index in agent_order:
        rows.append(
            {
                "unit_id": f"x|line-{index}",
                "arm": "agent",
                "metrics": {"chrf": agent_scores[index]},
                "metadata": {"language_code": "x"},
            }
        )
    return {"raw_arm": "raw", "agent_arm": "agent", "per_translation_rows": rows}


def test_model_interaction_joins_asynchronous_rows_by_unit_id():
    luna = ANALYSIS.paired_deltas(analysis_rows([10, 20, 30], [11, 22, 33]))
    terra = ANALYSIS.paired_deltas(
        analysis_rows([10, 20, 30], [14, 25, 36], agent_order=(1, 2, 0))
    )

    result = ANALYSIS.interaction(luna, terra, samples=100)

    assert result["mean_difference"] == 3.0
    assert result["language_mean_interactions"] == {"x": 3.0}
