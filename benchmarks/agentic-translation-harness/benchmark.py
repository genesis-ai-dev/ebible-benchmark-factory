"""Metadata entry point for the project-level translation-agent benchmark.

This experiment is session-based rather than one-API-call-per-TrialSpec, so it
uses ``run_codex.py`` instead of the generic factory runner.
"""

from project import ARMS, frozen_tasks, load_plan


def build_sessions() -> list[dict[str, str]]:
    plan = load_plan()
    tasks = frozen_tasks(plan)
    return [
        {"arm": arm, "language_code": language["code"]}
        for language in plan["language_panel"]
        for arm in ARMS
        if language["code"] in tasks
    ]
