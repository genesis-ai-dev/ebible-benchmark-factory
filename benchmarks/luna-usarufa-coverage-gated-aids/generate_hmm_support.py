"""Freeze independent eflomal HMM support for hybrid alignment candidates.

Requires the optional GPL-3.0 `eflomal==2.0.0` package. Only the 600 approved
parallel rows are aligned; evaluation references are never read.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import eflomal


ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).parent / "data"
APPROVED = Path(__file__).parents[1] / "luna-language-profile/data/approved_indices.json"
EVALUATION = DATA / "evaluation_indices.json"
TOKEN_RE = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*", re.UNICODE)


def lexical_tokens(text: str) -> tuple[str, ...]:
    return tuple(match.group(0).casefold() for match in TOKEN_RE.finditer(text))


def _links(line: str) -> set[tuple[int, int]]:
    return {
        tuple(int(part) for part in item.split("-"))
        for item in line.split()
    }


def main() -> None:
    corpus = Path(os.environ["EBIBLE_CORPUS_DIR"])
    source_lines = (corpus / "eng-engULB.txt").read_text(encoding="utf-8").splitlines()
    target_lines = (corpus / "usa-usa.txt").read_text(encoding="utf-8").splitlines()
    approved = json.loads(APPROVED.read_text(encoding="utf-8"))
    evaluation = json.loads(EVALUATION.read_text(encoding="utf-8"))
    source_tokens = [lexical_tokens(source_lines[index]) for index in approved]
    target_tokens = [lexical_tokens(target_lines[index]) for index in approved]

    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        source_path = directory / "source.txt"
        target_path = directory / "target.txt"
        forward_path = directory / "forward.links"
        reverse_path = directory / "reverse.links"
        source_path.write_text(
            "\n".join(" ".join(tokens) for tokens in source_tokens) + "\n",
            encoding="utf-8",
        )
        target_path.write_text(
            "\n".join(" ".join(tokens) for tokens in target_tokens) + "\n",
            encoding="utf-8",
        )
        with source_path.open(encoding="utf-8") as source_input, target_path.open(
            encoding="utf-8"
        ) as target_input:
            eflomal.Aligner(model=3).align(
                source_input,
                target_input,
                links_filename_fwd=str(forward_path),
                links_filename_rev=str(reverse_path),
                quiet=True,
            )
        forward = forward_path.read_text(encoding="utf-8").splitlines()
        reverse = reverse_path.read_text(encoding="utf-8").splitlines()

    query_vocabulary = {
        token
        for index in evaluation
        for token in lexical_tokens(source_lines[index])
    }
    counts: dict[str, Counter[str]] = {
        token: Counter() for token in query_vocabulary
    }
    source_occurrences: Counter[str] = Counter()
    for source, target, forward_line, reverse_line in zip(
        source_tokens, target_tokens, forward, reverse, strict=True
    ):
        source_occurrences.update(
            token for token in source if token in query_vocabulary
        )
        intersection = _links(forward_line).intersection(_links(reverse_line))
        for source_position, target_position in intersection:
            if source_position >= len(source) or target_position >= len(target):
                raise ValueError("eflomal emitted an out-of-range alignment")
            source_token = source[source_position]
            if source_token in counts:
                counts[source_token][target[target_position]] += 1

    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "method": "eflomal_model_3_forward_reverse_intersection",
        "eflomal_version": "2.0.0",
        "approved_pair_count": len(approved),
        "minimum_agreement_count_for_prompt": 2,
        "source_terms": {
            source: {
                "source_occurrences": source_occurrences[source],
                "target_alignment_counts": dict(counter.most_common()),
            }
            for source, counter in sorted(counts.items())
        },
    }
    path = DATA / "hmm_support.json"
    path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(path)


if __name__ == "__main__":
    main()
