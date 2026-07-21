from ebiblebench.prompts import parse_tagged_output


def test_parse_tagged_output_prefers_nonempty_tag_body():
    assert parse_tagged_output("preface <translation>target text</translation>") == "target text"


def test_parse_tagged_output_recovers_text_outside_empty_tag_pair():
    assert (
        parse_tagged_output("target text<translation></translation>")
        == "target text"
    )
