from ebiblebench.contrastive import MaskedContrastRetriever


IGNORED = {"a", "and", "is", "the", "to"}


def _rows(target_suffix: str = ""):
    return [
        (1, "The sailor lowered the anchor into the sea", f"T-SAILOR{target_suffix}"),
        (2, "The sailor lowered the basket into the sea", f"T-BASKET{target_suffix}"),
        (3, "The farmer carried the anchor into the barn", f"T-FARM{target_suffix}"),
        (4, "The teacher opened the book", f"T-BOOK{target_suffix}"),
        (5, "The sailor repaired the anchor beside the ship", f"T-REPAIR{target_suffix}"),
    ]


def test_masked_contrast_selects_source_matched_positive_and_negative():
    retriever = MaskedContrastRetriever(_rows(), ignored_unigrams=IGNORED)
    evidence = retriever.evidence(
        "The sailor dropped the anchor into the sea",
        maximum_pairs=1,
        minimum_score=0.0,
        maximum_document_fraction=1.0,
    )

    assert len(evidence) == 1
    row = evidence[0]
    assert row.focus == "the anchor into" or "anchor" in row.focus
    assert "anchor" in row.positive_source.casefold()
    assert row.positive_index != row.negative_index
    assert row.positive_target.startswith("T-")


def test_selection_is_invariant_to_target_text():
    first = MaskedContrastRetriever(_rows("-A"), ignored_unigrams=IGNORED)
    second_rows = [
        (index, source, f"COMPLETELY-DIFFERENT-{6 - index}")
        for index, source, _ in _rows("-B")
    ]
    second = MaskedContrastRetriever(second_rows, ignored_unigrams=IGNORED)

    left = first.evidence(
        "The sailor dropped the anchor into the sea",
        maximum_pairs=3,
        minimum_score=0.0,
        maximum_document_fraction=1.0,
    )
    right = second.evidence(
        "The sailor dropped the anchor into the sea",
        maximum_pairs=3,
        minimum_score=0.0,
        maximum_document_fraction=1.0,
    )

    assert [
        (row.focus, row.positive_index, row.negative_index, row.score)
        for row in left
    ] == [
        (row.focus, row.positive_index, row.negative_index, row.score)
        for row in right
    ]


def test_baseline_rows_are_never_reused_as_contrast_rows():
    retriever = MaskedContrastRetriever(_rows(), ignored_unigrams=IGNORED)
    evidence = retriever.evidence(
        "The sailor dropped the anchor into the sea",
        baseline_indices={1, 2},
        maximum_pairs=3,
        minimum_score=0.0,
        maximum_document_fraction=1.0,
    )

    assert all(row.positive_index not in {1, 2} for row in evidence)
    assert all(row.negative_index not in {1, 2} for row in evidence)


def test_phrase_inventory_rejects_function_word_boundaries():
    retriever = MaskedContrastRetriever(_rows(), ignored_unigrams=IGNORED)
    evidence = retriever.evidence(
        "The sailor dropped the anchor into the sea",
        maximum_pairs=20,
        minimum_score=0.0,
        maximum_document_fraction=1.0,
    )

    assert all(not row.focus.startswith("the ") for row in evidence)
    assert all(not row.focus.endswith(" into") for row in evidence)
