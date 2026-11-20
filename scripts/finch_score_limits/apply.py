"""Install the capped gold-corruption scorer into a Finch checkout."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCORE_SRC = HERE / "score.py"
FINCH = Path("/Users/daniellosey/Documents/Finch")
SCORE_DST = FINCH / "benchmarks/agentic/tasks/gold_corruption/score.py"
CONTROL = FINCH / "benchmarks/agentic/runs/gold-corruption-v4/control.py"

FUNC_RE = re.compile(
    r"def campaign_score\(artifact: Path, split: str = [\"']train[\"'](?:, best: Path \| None = None)?\) -> dict:\n"
    r"(?:[ \t].*\n|\n)+?"
    r"(?=\ndef |\nif __name__|\Z)"
)

NEW_SCORE = '''def campaign_score(artifact: Path, split: str = "train", best: Path | None = None) -> dict:
    env = os.environ.copy()
    env["FINCH_SEALED_OK"] = "1"
    env.setdefault("FINCH_SCORE_SECONDS", "240")
    env.setdefault("FINCH_SCORE_MEM_BYTES", str(3 * 1024 * 1024 * 1024))
    timeout = int(env["FINCH_SCORE_SECONDS"]) + 60
    cmd = [sys.executable, str(SCORER), str(artifact), f"--{split}"]
    if best is not None and Path(best).exists():
        cmd.extend(["--best", str(best)])
    SCORE_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with SCORE_LOCK.open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            out = subprocess.check_output(cmd, text=True, env=env, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {
                "task": "gold_corruption",
                "split": split,
                "score": 0.0,
                "right_on_humans": 0.0,
                "detail": {"piles": {}},
                "errors": [f"score exceeded {timeout}s"],
            }
    return json.loads(out)

'''


def ensure_import(text: str, line: str) -> str:
    if re.search(rf"^import {re.escape(line.split()[-1])}$", text, re.M) or line in text:
        return text
    for needle in ("import subprocess\n", "import sys\n", "from pathlib import Path\n"):
        if needle in text:
            return text.replace(needle, needle + line + "\n", 1)
    raise SystemExit(f"could not insert {line!r}")


def ensure_lock(text: str) -> str:
    if "SCORE_LOCK" in text:
        return text
    match = re.search(r"^SCORER = .+\n", text, re.M)
    if not match:
        raise SystemExit("could not find SCORER assignment")
    return text[: match.end()] + 'SCORE_LOCK = ROOT / ".score.lock"\n' + text[match.end() :]


def patch_contract(path: Path) -> None:
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    note = (
        "Sealed scoring loads one language at a time and reloads the artifact "
        "after each language. A process that exceeds about 3 GB or 4 minutes "
        "scores 0. `corpus` is still every remaining verse; it also has "
        "`by_gold` and `by_fold` maps built once.\n"
    )
    if "one language at a time" in text:
        return
    path.write_text(text.rstrip() + "\n\n" + note, encoding="utf-8")


def main() -> None:
    if not SCORE_SRC.exists():
        raise SystemExit(f"missing {SCORE_SRC}")
    if not SCORE_DST.parent.exists():
        raise SystemExit(f"missing Finch task dir: {SCORE_DST.parent}")
    shutil.copyfile(SCORE_SRC, SCORE_DST)
    text = CONTROL.read_text(encoding="utf-8")
    Path("/tmp/v4_control_campaign_score.txt").write_text(text, encoding="utf-8")
    if "fcntl.flock" in text and "FINCH_SCORE_SECONDS" in text:
        print("control.py already has the lock and timeout")
    else:
        text = ensure_import(text, "import fcntl")
        text = ensure_lock(text)
        match = FUNC_RE.search(text)
        if not match:
            raise SystemExit(
                "could not find campaign_score; dumped control.py to "
                "/tmp/v4_control_campaign_score.txt"
            )
        text = text[: match.start()] + NEW_SCORE + text[match.end() :]
        CONTROL.write_text(text, encoding="utf-8")
        print("patched", CONTROL)
    patch_contract(FINCH / "benchmarks/agentic/tasks/gold_corruption/CONTRACT.md")
    marker = "one language at a time"
    installed = marker in SCORE_DST.read_text(encoding="utf-8")
    print("installed", SCORE_DST, "ok" if installed else "UNEXPECTED CONTENTS")


if __name__ == "__main__":
    main()
