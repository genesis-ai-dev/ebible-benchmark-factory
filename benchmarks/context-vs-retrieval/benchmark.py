"""Example of a production-shaped prompt-allocation benchmark."""

from ebiblebench.builders import TranslationArm, build_translation_trials


ARMS = (
    TranslationArm(
        name="retrieved_15",
        retrieved_examples=15,
        history_mode="none",
    ),
    TranslationArm(
        name="retrieved_10_context_5",
        retrieved_examples=10,
        history_mode="gold",
    ),
)


def build_trials(context):
    return build_translation_trials(context, ARMS)
