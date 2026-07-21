from ebiblebench.alignment import LexicalHint
from ebiblebench.contextual_lexicon import MaskedContextConcordancer


def test_masked_context_prefers_matching_sense_and_returns_full_form():
    rows = [
        (1, "they grind their teeth in anger", "ira tooth-grinding-x"),
        (2, "women grind grain with a hand mill", "fem grain-milling-y"),
        (3, "people grind grain into flour", "folk grain-milling-z"),
    ]
    concordancer = MaskedContextConcordancer(rows)
    evidence = concordancer.evidence(
        "two women grind grain at the mill",
        [LexicalHint("grind", ("grain-milling",), 0.8, 2)],
    )
    assert evidence[0].index == 2
    assert evidence[0].attested_target_forms == ("grain-milling-y",)


def test_contextual_concordance_never_emits_bare_stem():
    rows = [
        (1, "the beast rose", "full-beast-form appeared"),
        (2, "the beast fell", "other-beast-form vanished"),
    ]
    evidence = MaskedContextConcordancer(rows).evidence(
        "the beast was thrown",
        [LexicalHint("the beast", ("beast",), 1.0, 2)],
    )
    assert evidence
    assert evidence[0].attested_target_forms[0] != "beast"


def test_focuses_keep_aligner_confidence_order_not_cross_query_cosine_order():
    rows = [
        (1, "rare name arrived", "rare-full arrived"),
        (2, "common people arrived nearby", "common-full arrived"),
        (3, "common people stayed nearby", "common-full stayed"),
    ]
    evidence = MaskedContextConcordancer(rows).evidence(
        "rare name and common people stayed nearby",
        [
            LexicalHint("rare name", ("rare",), 0.9, 2),
            LexicalHint("common people", ("common",), 0.3, 20),
        ],
    )
    assert [row.focus for row in evidence] == ["rare name", "common people"]
