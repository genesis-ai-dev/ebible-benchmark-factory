#!/usr/bin/env python3
"""Use the shared frozen-candidate analysis for a Fable judge run."""

from __future__ import annotations

import runpy
from pathlib import Path


if __name__ == "__main__":
    runpy.run_path(
        str(
            Path(__file__).parent.parent
            / "luna-gata-source-judge-confirmation"
            / "analyze.py"
        ),
        run_name="__main__",
    )
