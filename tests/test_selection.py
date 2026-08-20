import pytest

from ebiblebench.selection import (
    CharNgramLanguageModel,
    chrf_mbr_select,
    expected_best_of_n,
)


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


def test_character_language_model_selects_attested_sequence():
    model = CharNgramLanguageModel.fit(
        ["alpha beta alpha", "alpha beta gamma"], order=3, alpha=0.1
    )
    result = model.select(["alpha beta", "zzzz zzzz"])
    assert result.selected_index == 0
    assert result.scores[0] > result.scores[1]


def test_character_language_model_normalizes_case_and_whitespace():
    model = CharNgramLanguageModel.fit(["Alpha   Beta"], order=3)
    assert model.score("alpha beta") == pytest.approx(model.score(" ALPHA\nBETA "))


def test_expected_best_of_n_is_mean_then_max():
    scores = [1.0, 3.0, 2.0, 4.0]
    assert expected_best_of_n(scores, 1) == pytest.approx(2.5)
    assert expected_best_of_n(scores, 4) == pytest.approx(4.0)
    assert expected_best_of_n(scores, 2) == pytest.approx(10 / 3)


def test_expected_best_of_n_validates_inputs():
    with pytest.raises(ValueError, match="at least one"):
        expected_best_of_n([1.0], 0)
    with pytest.raises(ValueError, match="cannot exceed"):
        expected_best_of_n([1.0, 2.0], 3)


def test_character_language_model_validates_inputs():
    with pytest.raises(ValueError, match="order"):
        CharNgramLanguageModel.fit(["text"], order=1)
    with pytest.raises(ValueError, match="alpha"):
        CharNgramLanguageModel.fit(["text"], alpha=0)
    with pytest.raises(ValueError, match="non-empty training"):
        CharNgramLanguageModel.fit(["  "])
    model = CharNgramLanguageModel.fit(["text"])
    with pytest.raises(ValueError, match="empty text"):
        model.score("  ")
    with pytest.raises(ValueError, match="at least two"):
        model.select(["one"])
