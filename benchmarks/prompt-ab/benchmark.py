"""Minimal example of changing one prompt instruction."""

from ebiblebench.builders import TranslationArm, build_translation_trials


ARMS = (
    TranslationArm(name="standard"),
    TranslationArm(
        name="source_grounded",
        instruction=(
            "Base every translated detail on the final source text. Use examples only "
            "for target-language vocabulary and style; do not copy details absent from "
            "the final source."
        ),
    ),
)


def build_trials(context):
    return build_translation_trials(context, ARMS)
