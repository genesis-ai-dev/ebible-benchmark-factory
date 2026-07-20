"""Example of swapping an offline component while holding prompts fixed."""

from ebiblebench.builders import TranslationArm, build_translation_trials


ARMS = (
    TranslationArm(
        name="branching",
        retrieval_strategy="branching",
        history_mode="gold",
    ),
    TranslationArm(
        name="plain_bm25",
        retrieval_strategy="bm25",
        history_mode="gold",
    ),
    TranslationArm(
        name="random_control",
        retrieval_strategy="random",
        history_mode="gold",
    ),
)


def build_trials(context):
    return build_translation_trials(context, ARMS)
