# Fable on two Usarufa hard cases

Run: `20260721T210439Z-fable-usarufa-hard-cases-e399b52b`

| Verse | Luna mean | Luna best | Fable | Fable vs mean | Fable vs best |
|---|---:|---:|---:|---:|---:|
| Acts 10:12 | 18.43 | 20.36 | 19.52 | +1.09 | -0.84 |
| Revelation 6:13 | 19.32 | 22.70 | 32.07 | +12.75 | +9.37 |
| Two-case mean | 18.88 | 21.53 | 25.80 | +6.92 | +4.27 |

Fable's TER was 100.00 on Acts and 89.47 on Revelation, better than every Luna
candidate for those verses. Both exact `anthropic/claude-fable-5` calls
succeeded through Google with low reasoning, 40.5 mean reported reasoning
tokens, and no format repair.

## Qualitative inspection

**Revelation 6:13 is the compelling case.** The Luna candidates either omit
large portions of the fig-tree/storm comparison or realize it in visibly
fragmented clauses. Fable's output follows the source and reference structure:
stars fall from heaven to earth, then a large fig tree is shaken, its unripe
fruit falls, and the comparison resolves back to falling. Its target forms for
stars/heaven, earth/fall, fig tree, and fruit are supported by independently
retrieved gold examples. The +9.37 chrF++ advantage over the best Luna draw is
large enough to match the visible structural repair.

**Acts 10:12 is mixed but encouraging.** Fable produces a much more compact
sentence and appears to retain the four-footed-animal, earth-crawling, and bird
categories. Its TER is substantially better, but chrF++ is 0.84 below Luna's
best draw. Some compounds are not directly attested in the retrieved examples,
so judging their morphology would require a Usarufa speaker. I would call it
plausibly cleaner than Luna, not a demonstrated win.

## Cost and claim boundary

The two Fable calls cost **$0.08812**. An expected two Luna calls on these
prompts cost about $0.00404; all six existing Luna candidates cost $0.01212.
Fable was therefore about 22x one Luna draw or 7.3x the three-draw workflow.

These verses were deliberately chosen after Luna struggled. The result shows
that Fable *can* escape a severe Luna failure, especially on Revelation 6:13;
it does not estimate how often that happens or establish an average model
advantage.
