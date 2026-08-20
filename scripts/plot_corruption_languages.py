"""Draw the L0003 language-profile SVG from the two scored extracts."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "gold-corruption-language-profile.svg"

PANELS = (
    {
        "key": "first",
        "title": "First extract",
        "subtitle": "18 languages · 80 shared NT verses · used to pick the detector",
        "score_path": ROOT / "benchmark-data/gold-corruption-v1/saved/l0003-by-language.json",
        "lang_path": ROOT / "benchmark-data/gold-corruption-v1/data/languages.json",
    },
    {
        "key": "new",
        "title": "New languages",
        "subtitle": "19 languages · 40 new NT verses · never used to pick",
        "score_path": ROOT / "benchmark-data/gold-corruption-confirm-v1/l0003-by-language.json",
        "lang_path": ROOT / "benchmark-data/gold-corruption-confirm-v1/data/languages.json",
    },
)

DOTS = (
    ("human", "leave real"),
    ("omit", "missing word"),
    ("neighbor_graft", "pasted neighbor"),
    ("name_number", "name / number"),
    ("char_edit", "typo"),
)


def load_panel(spec: dict) -> dict:
    scores = json.loads(spec["score_path"].read_text(encoding="utf-8"))
    languages = {
        row["code"]: row
        for row in json.loads(spec["lang_path"].read_text(encoding="utf-8"))["languages"]
    }
    rows = []
    for code, result in scores["by_language"].items():
        meta = languages[code]
        rows.append(
            {
                "code": code,
                "name": meta["name"],
                "role": meta["role"],
                "fitness": result["fitness"],
                "acc": result["accuracy_by_break_type"],
            }
        )
    rows.sort(key=lambda row: (-(row["role"] == "high"), -row["fitness"]))
    return {
        **spec,
        "fitness": scores["fitness"],
        "by_type": scores["accuracy_by_break_type"],
        "rows": rows,
    }


def x_of(value: float, left: float, right: float) -> float:
    return left + max(0.0, min(1.0, value)) * (right - left)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    panels = [load_panel(spec) for spec in PANELS]
    width = 1200
    left, right = 300, 1100
    row_h = 34
    header = 108
    tier_h = 36
    footer = 48

    y = header
    layout = []
    for panel in panels:
        layout.append(("panel", y, panel))
        y += 28
        for role, label in (("high", "Higher-resource"), ("sparse", "Sparse")):
            group = [row for row in panel["rows"] if row["role"] == role]
            layout.append(("tier", y, label, mean([row["fitness"] for row in group]), len(group)))
            y += tier_h
            for row in group:
                layout.append(("row", y, row, panel["key"]))
                y += row_h
        y += 18
    height = y + footer

    ticks = [0.0, 0.25, 0.50, 0.75, 1.0]
    parts = [
        f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">
  <title id="title">L0003 gold-corruption detector across 37 languages</title>
  <desc id="description">Score on the first 18-language extract and on 19 unused languages. Chance is 0.50. Diamonds are the language score. Circles are leave-real, missing-word, pasted-neighbor, name/number, and typo accuracy.</desc>
  <style>
    .background {{ fill: #ffffff; }}
    .title, .subtitle, .tier-title, .tier-summary, .language, .code, .score, .tick, .note, .panel {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #24292f; }}
    .title {{ font-size: 25px; font-weight: 500; }}
    .subtitle, .tier-summary, .code, .tick, .note {{ font-size: 13px; fill: #57606a; }}
    .panel {{ font-size: 17px; font-weight: 500; }}
    .tier-title {{ font-size: 15px; font-weight: 500; }}
    .language {{ font-size: 14px; }}
    .score {{ font-size: 12px; font-weight: 500; }}
    .grid {{ stroke: #d8dee4; stroke-width: 1; }}
    .chance {{ stroke: #cf222e; stroke-width: 1; stroke-dasharray: 4 3; }}
    .row-guide {{ stroke: #eaeef2; stroke-width: 1; }}
    .divider {{ stroke: #d0d7de; stroke-width: 1; }}
    .dot {{ opacity: .52; }}
    .mean {{ stroke-width: 1.5; }}
    .first .dot, .first .mean {{ fill: #8250df; stroke: #8250df; }}
    .new .dot, .new .mean {{ fill: #1a7f37; stroke: #1a7f37; }}
    @media (prefers-color-scheme: dark) {{
      .background {{ fill: #0d1117; }}
      .title, .panel, .tier-title, .language, .score {{ fill: #f0f6fc; }}
      .subtitle, .tier-summary, .code, .tick, .note {{ fill: #8c959f; }}
      .grid {{ stroke: #30363d; }}
      .row-guide, .divider {{ stroke: #21262d; }}
      .chance {{ stroke: #f85149; }}
      .first .dot, .first .mean {{ fill: #d2a8ff; stroke: #d2a8ff; }}
      .new .dot, .new .mean {{ fill: #3fb950; stroke: #3fb950; }}
    }}
  </style>
  <rect class="background" width="{width}" height="{height}" rx="10"/>
  <text class="title" x="58" y="42">Does the detector still work on languages it never saw?</text>
  <text class="subtitle" x="58" y="69">37 languages · diamond is the language score · circles are leave-real, missing word, pasted neighbor, name/number, typo · chance is 0.50</text>
'''
    ]
    for tick in ticks:
        x = x_of(tick, left, right)
        parts.append(
            f'  <g><line class="grid" x1="{x:.1f}" y1="{header - 8}" x2="{x:.1f}" y2="{height - footer + 8}"/><text class="tick" x="{x:.1f}" y="{header - 16}" text-anchor="middle">{tick:.2f}</text></g>\n'
        )
    chance_x = x_of(0.5, left, right)
    parts.append(
        f'  <line class="chance" x1="{chance_x:.1f}" y1="{header - 8}" x2="{chance_x:.1f}" y2="{height - footer + 8}"/>\n'
    )

    for item in layout:
        kind = item[0]
        if kind == "panel":
            _, y0, panel = item
            parts.append(
                f'  <text class="panel" x="58" y="{y0}">{panel["title"]}</text>'
                f'<text class="tier-summary" x="{right}" y="{y0}" text-anchor="end">score {panel["fitness"]:.3f} · {panel["subtitle"]}</text>\n'
            )
        elif kind == "tier":
            _, y0, label, avg, n = item
            parts.append(
                f'  <g><text class="tier-title" x="58" y="{y0}">{label}</text>'
                f'<text class="tier-summary" x="{right}" y="{y0}" text-anchor="end">mean {avg:.3f} · {n} languages</text></g>\n'
            )
        else:
            _, y0, row, panel_key = item
            mid = y0
            parts.append(
                f'  <g class="language-row {panel_key}" role="group" aria-label="{row["name"]} ({row["code"]}), score {row["fitness"]:.3f}">\n'
                f'    <text class="language" x="58" y="{mid}">{row["name"]}</text>\n'
                f'    <text class="code" x="270" y="{mid}" text-anchor="end">{row["code"]}</text>\n'
                f'    <line class="row-guide" x1="{left}" y1="{mid - 5}" x2="{right}" y2="{mid - 5}"/>\n'
            )
            offsets = (-8, -4, 0, 4, 8)
            for (key, _label), dy in zip(DOTS, offsets):
                cx = x_of(row["acc"].get(key, 0.0), left, right)
                parts.append(f'    <circle class="dot" cx="{cx:.1f}" cy="{mid + dy - 5:.1f}" r="4"/>\n')
            mx = x_of(row["fitness"], left, right)
            parts.append(
                f'    <path class="mean" d="M {mx:.1f} {mid - 12:.1f} L {mx + 7:.1f} {mid - 5:.1f} L {mx:.1f} {mid + 2:.1f} L {mx - 7:.1f} {mid - 5:.1f} Z"/>\n'
                f'    <text class="score" x="{mx + 12:.1f}" y="{mid}">{row["fitness"]:.3f}</text>\n'
                f"  </g>\n"
            )

    parts.append(
        f'  <text class="note" x="58" y="{height - 20}">Purple is the first extract. Green is new languages. The red dashed line is chance (always-flag or never-flag). Wrong-verse copies are omitted from the dots because they are essentially always caught.</text>\n'
        f"</svg>\n"
    )
    OUT.write_text("".join(parts), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
