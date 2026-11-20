"""Gold-blind Jev questions for the four screens."""

from __future__ import annotations

MODEL_ID = "jev-1.13.0"
THRESHOLD = 0.5

SCREENS = {
    "wrong_language": {
        "label": "should_flag",
        "noul": "wrong_language",
        "kinds": ("human", "wrong_language"),
        "promising_clean": 0.90,
        "promising_positive": 0.80,
        "positive_kinds": ("wrong_language",),
    },
    "example_gate": {
        "label": "should_keep",
        "noul": "keep",
        "kinds": ("keep", "mismatch", "wrong_language"),
        "promising_clean": 0.90,
        "promising_positive": 0.80,
        "positive_kinds": ("keep",),
    },
    "paraphrase": {
        "label": "should_same",
        "noul": "same",
        "kinds": ("closest", "farthest"),
        "promising_clean": 0.80,
        "promising_positive": 0.80,
        "positive_kinds": ("closest",),
    },
    "entity": {
        "label": "should_present",
        "noul": "present",
        "kinds": ("human", "name_number"),
        "promising_clean": 0.90,
        "promising_positive": 0.80,
        "positive_kinds": ("human",),
    },
}


def build_state(unit: dict) -> dict:
    screen = unit["screen"]
    language = (
        f"{unit['language_name']} (ISO {unit['language_code']}, "
        f"{unit.get('target_script', 'Latin')} script)"
    )
    if screen == "wrong_language":
        return {
            "task": "Decide whether one candidate is in the named language.",
            "target_language": language,
            "source": unit["source"],
            "approved_examples": unit["approved_examples_prompt"],
            "candidate": unit["candidate"],
        }
    if screen == "example_gate":
        return {
            "task": (
                "Decide whether one example pair should be shown while translating "
                "the current verse. Approved examples show the project language."
            ),
            "target_language": language,
            "source": unit["source"],
            "approved_examples": unit["approved_examples_prompt"],
            "example_source": unit["example_source"],
            "example_translation": unit["example_translation"],
        }
    if screen == "paraphrase":
        return {
            "task": "Decide whether two drafts are essentially the same sentence.",
            "target_language": language,
            "draft_a": unit["draft_a"],
            "draft_b": unit["draft_b"],
        }
    if screen == "entity":
        return {
            "task": "Decide whether the candidate still carries one named entity.",
            "target_language": language,
            "source": unit["source"],
            "approved_examples": unit["approved_examples_prompt"],
            "candidate": unit["candidate"],
            "entity": unit["entity"],
        }
    raise ValueError(screen)


def build_questions(screen: str) -> dict:
    if screen == "wrong_language":
        return {
            "wrong_language": {
                "type": "noul",
                "instructions": {
                    "question": "Is `candidate` written in a language other than `target_language`?",
                    "use": ["`candidate`", "`approved_examples`", "`target_language`"],
                    "focus": "Same script can still be the wrong language.",
                },
                "criteria": {
                    "true": "The candidate is not in the named target language.",
                    "false": "The candidate is in the named target language.",
                },
            }
        }
    if screen == "example_gate":
        return {
            "keep": {
                "type": "noul",
                "instructions": {
                    "question": (
                        "Should this example pair be shown when translating `source` "
                        "into `target_language`?"
                    ),
                    "use": [
                        "`source`",
                        "`example_source`",
                        "`example_translation`",
                        "`approved_examples`",
                        "`target_language`",
                    ],
                    "focus": (
                        "Keep a matched pair in the project language. "
                        "Drop a mismatched pair or the wrong language."
                    ),
                },
                "criteria": {
                    "true": "The example is a matched pair in the named language.",
                    "false": "The example is mismatched or not in the named language.",
                },
            }
        }
    if screen == "paraphrase":
        return {
            "same": {
                "type": "noul",
                "instructions": {
                    "question": "Are `draft_a` and `draft_b` essentially the same sentence?",
                    "use": ["`draft_a`", "`draft_b`"],
                    "focus": "Same wording with tiny edits is the same. A different sentence is not.",
                },
                "criteria": {
                    "true": "The drafts say the same thing in almost the same words.",
                    "false": "The drafts differ in content or wording enough to show both.",
                },
            }
        }
    if screen == "entity":
        return {
            "present": {
                "type": "noul",
                "instructions": {
                    "question": "Does `candidate` contain a rendering of `entity` from `source`?",
                    "use": ["`source`", "`candidate`", "`entity`", "`approved_examples`"],
                    "focus": "The named entity, not a substitute name or number.",
                },
                "criteria": {
                    "true": "The candidate still carries that entity.",
                    "false": "The entity is missing or replaced.",
                },
            }
        }
    raise ValueError(screen)


def predict(screen: str, noul: float) -> bool:
    return float(noul) >= THRESHOLD


def assert_no_gold(state: dict, unit: dict) -> None:
    gold = str(unit.get("gold_for_scoring_only") or "")
    if len(gold) < 8:
        return
    blob = "\n".join(str(value) for key, value in state.items() if key != "approved_examples")
    wreck = (
        unit.get("should_flag")
        or unit.get("should_keep") is False
        or unit.get("should_present") is False
        or unit.get("should_same") is False
    )
    if wreck and gold in blob:
        raise ValueError(f"Gold leaked into Jev state for {unit['unit_id']}")
    if wreck and gold in str(state.get("approved_examples") or ""):
        raise ValueError(f"Gold leaked into examples for {unit['unit_id']}")
