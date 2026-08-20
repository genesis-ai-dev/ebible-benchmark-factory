"""Score a flag() artifact per language and write JSON."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ebiblebench.corruption_fitness import (  # noqa: E402
    evaluate,
    from_flag,
    iter_language_items,
    joint_from_language_results,
    load_flag,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    n_languages = len(
        json.loads((args.dataset / "data" / "languages.json").read_text(encoding="utf-8"))[
            "languages"
        ]
    )
    by_language = {}
    n_items = 0
    started = time.time()
    for index, (language, items) in enumerate(iter_language_items(args.dataset), start=1):
        t0 = time.time()
        by_language[language] = evaluate(from_flag(load_flag(args.artifact)), items)
        n_items += len(items)
        print(
            f"[{index}/{n_languages}] {language} "
            f"fitness={by_language[language]['fitness']:.4f} "
            f"in {time.time() - t0:.1f}s",
            flush=True,
        )

    joint = joint_from_language_results(by_language)
    payload = {
        "artifact": str(args.artifact),
        "dataset": str(args.dataset),
        "elapsed_s": time.time() - started,
        "by_language": by_language,
        "n_languages": len(by_language),
        "n_items": n_items,
        **joint,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"fitness": payload["fitness"], "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
