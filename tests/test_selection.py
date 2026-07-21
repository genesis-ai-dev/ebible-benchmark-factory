import pytest

from ebiblebench.selection import chrf_mbr_select


def test_chrf_mbr_selects_consensus_candidate():
    result = chrf_mbr_select(
        [
            "alpha beta gamma",
            "alpha beta gamma",
            "unrelated output",
        ]
    )
    assert result.selected_index == 0
    assert result.scores[0] == result.scores[1]
    assert result.scores[0] > result.scores[2]


def test_chrf_mbr_rejects_missing_or_empty_candidates():
    with pytest.raises(ValueError, match="at least two"):
        chrf_mbr_select(["one"])
    with pytest.raises(ValueError, match="non-empty"):
        chrf_mbr_select(["one", "  "])
