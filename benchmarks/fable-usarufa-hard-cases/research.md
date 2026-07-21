# Research note: two Fable Usarufa hard cases

This is intentionally not a statistical benchmark. Acts 10:12 and Revelation
6:13 were chosen after inspecting the latest Luna run because all three
20-example Luna drafts struggled and both verses have usable Usarufa
references. Each Fable call inherits the exact twenty examples, instructions,
and final source bytes from Luna candidate one. Only the requested model and
execution budget change.

The result can answer a narrow qualitative question: does Fable visibly escape
the omissions or malformed realization seen in these two cases? It cannot
estimate Fable's average advantage, significance, or cost-effectiveness. Exact
`anthropic/claude-fable-5` uses its minimum supported `low` reasoning effort.

## Result

Both calls succeeded for $0.08812. Fable scored 19.52 chrF++ on Acts 10:12,
1.09 above the Luna expected-draw mean but 0.84 below Luna's best of three. On
Revelation 6:13 it scored 32.07, 12.75 above Luna's mean and 9.37 above Luna's
best. Its TER was also better than every Luna candidate on both verses.

Manual inspection agrees that Revelation is a real qualitative improvement:
Fable preserves the stars falling from heaven, the fig-tree comparison,
storm-driven shaking, unripe fruit, and falling-to-earth structure using forms
supported by the retrieved examples. Acts is less decisive. Fable is concise
and appears to cover the animal, crawling, and bird categories, but several
compounds cannot be validated without a Usarufa speaker; its chrF remains just
below the best Luna draw.

The two-case mean is 25.80 chrF++ versus 18.88 for an expected Luna draw and
21.53 for Luna's within-case best of three. This is post-hoc descriptive
evidence only. Fable cost about 22 times one Luna draw, or 7.3 times all three
Luna candidates, on these same two prompts.
