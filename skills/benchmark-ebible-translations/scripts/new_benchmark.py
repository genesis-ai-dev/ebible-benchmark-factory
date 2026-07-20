#!/usr/bin/env python3
"""Create a benchmark directory using the repository's canonical scaffold."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from ebiblebench.factory import scaffold_benchmark  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--question")
    parser.add_argument(
        "--destination", type=Path, default=REPOSITORY_ROOT / "benchmarks"
    )
    args = parser.parse_args()
    print(scaffold_benchmark(args.name, args.destination, question=args.question))


if __name__ == "__main__":
    main()
