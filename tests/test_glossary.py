import pytest

from ebiblebench.glossary import attest_contiguous_form, parse_numbered_glossary


def test_parse_numbered_glossary_preserves_order_and_skip():
    assert parse_numbered_glossary("2 || beta\n1 || SKIP\n3 || gamma", 3) == (
        None,
        "beta",
        "gamma",
    )


def test_parse_numbered_glossary_rejects_missing_or_duplicate_rows():
    with pytest.raises(ValueError):
        parse_numbered_glossary("1 || x\n1 || y", 2)


def test_attestation_requires_compact_literal_approved_substring():
    target = "alpha ଗୁଡ଼ିକ beta gamma"
    assert attest_contiguous_form("ଗୁଡ଼ିକ", target) == "ଗୁଡ଼ିକ"
    assert attest_contiguous_form("invented", target) is None
    assert attest_contiguous_form("one two three", target, maximum_words=2) is None


def test_attestation_normalizes_unicode_without_tokenizing_target_script():
    composed = "caf\u00e9"
    decomposed = "cafe\u0301"
    assert attest_contiguous_form(decomposed, composed) == composed
