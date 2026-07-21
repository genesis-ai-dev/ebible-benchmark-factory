from ebiblebench.alignment import (
    IBM1LexicalAligner,
    SubwordAssociationAligner,
    lexical_tokens,
)


def test_lexical_tokens_preserve_unicode_compounds():
    assert lexical_tokens("Love—kárún-aimma isn't envy.") == (
        "love",
        "kárún-aimma",
        "isn't",
        "envy",
    )


def test_ibm1_returns_mutual_lexical_hints():
    bitext = [
        ("red bird flies", "ruga avis vola"),
        ("red fish swims", "ruga piscis nada"),
        ("blue bird sings", "blau avis canta"),
        ("blue fish sleeps", "blau piscis dorma"),
    ]
    aligner = IBM1LexicalAligner.fit(bitext, iterations=10)
    hints = aligner.hints(
        "the red bird",
        minimum_source_sentences=2,
        minimum_target_sentences=2,
        minimum_forward_probability=0.01,
        minimum_reverse_probability=0.01,
        minimum_confidence=0.01,
        maximum_source_document_fraction=1.0,
    )
    mapping = {hint.source: hint.targets for hint in hints}
    assert "ruga" in mapping["red"]
    assert "avis" in mapping["bird"]


def test_subword_alignment_finds_shared_stem_in_contextual_phrase():
    bitext = [
        ("his son arrived", "na-childax veni"),
        ("his son remained", "belchildax stay"),
        ("son of man arrived", "human-child veni"),
        ("son of man remained", "human-child stay"),
    ]
    aligner = SubwordAssociationAligner.fit(
        bitext,
        ignored_source_tokens={"his", "of"},
    )
    hints = aligner.hints(
        "life is in his son",
        minimum_target_precision=0.1,
        minimum_confidence=0.2,
    )
    mapping = {hint.source: hint.targets for hint in hints}
    assert any("childax" in target for target in mapping["his son"])
