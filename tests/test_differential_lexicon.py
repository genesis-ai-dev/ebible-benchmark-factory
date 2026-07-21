from ebiblebench.differential_lexicon import (
    DifferentialLexicon,
    unicode_surface_tokens,
)


def test_unicode_surface_tokens_preserve_target_marks_and_join_controls():
    assert unicode_surface_tokens("ଦୁତ୍‍ଇଂ, ଆବା।") == ("ଦୁତ୍‍ଇଂ", "ଆବା")


def test_repeated_differential_evidence_finds_shared_target_prefix():
    rows = [
        (0, "alpha red", "stemone x"),
        (1, "alpha blue", "stemtwo y"),
        (2, "alpha green", "stemthree z"),
        (3, "alpha gold", "stemfour q"),
        (4, "beta red", "other x"),
        (5, "beta blue", "other y"),
        (6, "beta green", "other z"),
        (7, "beta gold", "other q"),
        (8, "gamma red", "different x"),
        (9, "gamma blue", "different y"),
        (10, "gamma green", "different z"),
        (11, "gamma gold", "different q"),
    ]
    result = DifferentialLexicon(rows).induce(
        "alpha",
        minimum_prefix_clusters=3,
    )
    assert result is not None
    assert result.feature_kind == "prefix"
    assert result.feature == "stem"
    assert result.positive_document_frequency == 4
    assert result.background_document_frequency == 0


def test_no_lexeme_when_source_or_target_support_is_not_repeated():
    rows = [
        (0, "alpha red", "one"),
        (1, "alpha blue", "two"),
        (2, "beta green", "three"),
        (3, "beta gold", "four"),
    ]
    assert DifferentialLexicon(rows).induce("alpha") is None


def test_matched_controls_remove_a_shared_context_collocate():
    rows = [
        (0, "alpha scripture red", "termone scriptureword"),
        (1, "alpha scripture blue", "termtwo scriptureword"),
        (2, "alpha scripture green", "termthree scriptureword"),
        (3, "alpha scripture gold", "termfour scriptureword"),
        (4, "scripture red", "scriptureword x"),
        (5, "scripture blue", "scriptureword y"),
        (6, "scripture green", "scriptureword z"),
        (7, "scripture gold", "scriptureword q"),
        (8, "unrelated red", "other x"),
        (9, "unrelated blue", "other y"),
        (10, "unrelated green", "other z"),
        (11, "unrelated gold", "other q"),
    ]
    result = DifferentialLexicon(rows).induce_matched(
        "alpha scripture violet",
        "alpha",
        maximum_positive_documents=4,
        minimum_query_positive_similarity=0.0,
        minimum_prefix_clusters=3,
    )
    assert result is not None
    assert result.feature == "term"
    assert result.control_document_frequency == 0
    assert "scriptureword" not in result.attested_forms
