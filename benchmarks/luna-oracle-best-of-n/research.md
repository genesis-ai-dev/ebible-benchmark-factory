# Research contract: oracle Best-of-N ceiling

## Decision

Decide whether it is worth researching a real picker. This run does not choose
among drafts the way production would. After N independent Luna translations
exist, gold sentence chrF++ is allowed to name the best one. If that magic
picker still looks flat as N grows, later picker work cannot recover a curve
that is not in the samples.

## Why this is not the old N=3 judge work

Earlier Usarufa and Gata' studies froze N at 3 and compared pickers: chrF-MBR,
a source-grounded Luna judge, and a target character model. Those methods
answer "which draft do we ship?" This study answers the prior question: "as we
buy more independent drafts, does a better draft appear often enough to care?"

## Estimand

The experimental unit is one shared English verse in one sparse-panel language.
Each unit receives eight independent draws from the byte-identical ordinary
prompt: 20 approved gold examples and the unchanged final English source.

The oracle at N is the mean of the maximum gold chrF++ over every N-subset of
those eight scores. N=1 is the expected single draw. N=8 is the pool maximum.
Primary estimand: equal-language-weighted mean of oracle@8 minus oracle@1.
Secondary: the same contrast at N=2 and N=4, plus N=3 for continuity with the
old three-draw studies. Failed calls score as empty under intent-to-treat.

## Design

- Reuse the frozen 600-example approved pool from the Luna language profile.
- Use the same eight sparse languages as the low-resource Luna panel.
- Select five new shared verses from English source metadata and genre only:
  one Gospel, one Acts, one Pauline, one General Epistle, and one Revelation.
- Exclude the approved pool, every prior evaluation source, and normalized
  English duplicates. Target text is not read during selection.
- Keep prompts byte-identical across the eight candidate arms of a unit.
- Nested prefixes are a sensitivity check only. The primary curve uses all
  subsets so candidate labels do not matter.
- This is a development screen. A later picker, if warranted, needs a disjoint
  confirmation set.

## Promising rule

Pursue picker research if all of the following hold:

1. Language-weighted oracle@8 minus expected single draw is at least +1.0 chrF++.
2. The 95% language-blocked bootstrap interval is entirely positive.
3. At least 6 of 8 languages have a positive @8 gain.

If those pass but the gain lives in one or two languages, say so and do not
treat the ceiling as panel-general. Report diminishing returns (@4 minus @2,
@8 minus @4) and within-unit diversity. Do not claim a shippable workflow.
Do not treat a flat oracle curve as a picker failure.

## Cost

320 full calls plus a 24-call smoke. Stop and review if spend approaches $2.50.

## Result

Full run: `20260820T052720Z-luna-oracle-best-of-n-f7af0011`. Smoke
`20260820T052703Z-luna-oracle-best-of-n-b85141c4` is excluded from the estimate.
All 320 calls succeeded on exact `openai/gpt-5.6-luna` via OpenAI for $0.100298.
Forty-two outputs needed a tag repair; none were empty or truncated.

Language-weighted oracle minus expected single draw:

| N | Gain |
|---|-----:|
| 1 | 0.00 |
| 2 | +1.67 |
| 3 | +2.55 |
| 4 | +3.14 |
| 8 | **+4.44** `[+3.64, +5.44]` |

The @8 gain is positive in **8 of 8** languages, from +3.55 (Limbu) to +6.69
(Kaiwá). Increments stay material at the top of the grid: +1.46 from N=2 to
N=4, and +1.30 from N=4 to N=8. Almost every unit produced eight distinct
strings (mean unique drafts 7.8–8.0).

**Decision:** the frozen promising rule passes. A better draft is in the pool
often enough, on every language in this panel, that picker research is worth
doing. This does not identify a shippable picker. Gold chrF++ is a ceiling, not
a production method, and five verses per language remain a thin within-language
sample. The next experiment should test a gold-blind selector on these or a
disjoint candidate pool, not spend more N until a picker can use the existing
headroom.
