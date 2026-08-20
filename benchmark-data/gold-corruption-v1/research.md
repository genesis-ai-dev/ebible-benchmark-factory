# Can we tell a wrecked Bible verse from the real one?

Yes, well enough to catch the easy cases and about half of the hard
ones. The detector does not use a language model. It looks at other
published verses in the same language and flags a candidate when that
text does not behave like the rest of the translation.

## The job

eBible already has a finished human translation for each verse. Call
that the published verse. Someone can hand you either that verse or a
slightly wrecked copy of it. The detector must say which.

The wrecks are labeled:

1. **Wrong verse** — this English is paired with a different verse’s
   translation.
2. **Missing word** — one word was deleted.
3. **Pasted neighbor** — a word was taken from a nearby verse.
4. **Wrong name or number** — a name or a number was swapped.
5. **Typo** — one letter was added, dropped, or changed.

A detector that always says “broken,” or always says “fine,” scores
0.50 on the ruler used for these numbers. That score was half “leave
real verses alone” and half “catch each of those five wrecks,
averaged.” The current factory grade is the mean of those six
accuracies instead. Catching only wrong-verse copies cannot carry
the number.

The extract is 6,220 labeled rows: 80 New Testament verses, 18
languages, no model calls. Practice decides what to keep. A held-out
slice is scored every time and never used to choose.

## What the detector does

It gets the English, the verse under review, and a pile of other
published verses in the same language. First match wins.

1. **Empty text** is broken.
2. **This is already some other verse.** If this exact text — ignoring
   punctuation and case — is the published translation of a different
   English verse, it is the wrong verse.
3. **Another verse is sitting inside this one.** A long stretch of some
   other published verse was pasted in.
4. **The numbers changed.** In many of these translations, “12” stays
   “12” and “twelve” stays “twelve.” If the language usually copies
   numbers from English and this verse does not, flag it.
5. **A word that almost always copies is missing.** Some English words,
   especially names, show up unchanged most of the time. If exactly one
   of those is gone, flag it.
6. **The usual rendering of a name is missing, or the wrong name
   appeared.** From the other verses it learns things like: English
   “Peter” almost always becomes this one target word. If that word is
   required and absent, or it shows up when the English was not about
   Peter, flag it.
7. **A copied word is one letter off.**
8. **A tiny local edit makes the verse look published again.** It slides
   a 3-letter window across the verse. Real published text reuses the
   same short letter sequences. If a few windows are unique to this
   verse, it tries deleting, inserting, or swapping one or two letters
   at those spots. If that makes the unique windows disappear, it was
   probably a typo.

If none of those fire, the verse is treated as real.

## Result

Four independent search lines ran on the same data. The best detector
is lineage L0003, experiment 19.

| split | score | real verses left alone | wrong verse | missing word | pasted neighbor | name/number | typo |
|---|---:|---:|---:|---:|---:|---:|---:|
| practice | 0.750 | 0.899 | 1.000 | 0.499 | 0.391 | 0.468 | 0.651 |
| holdout | 0.760 | — | — | — | — | — | — |

The first search pass froze at 0.705, almost entirely on the back of
wrong-verse copies. This pass moved the hard wrecks: typos from 0.50
to 0.65, missing words to 0.50, pasted neighbors to 0.39. Holdout
moved with practice.

The other three lines finished at 0.745, 0.738, and 0.655. They
converged on the same checks. The late gain was loosening the typo
test so one cleared unique 3-letter window is enough.

The frozen file is [`saved/l0003.py`](saved/l0003.py). Score it with:

```bash
ebiblebench corruptions-score benchmark-data/gold-corruption-v1/saved/l0003.py
```

## New languages

The same frozen file was scored on 19 languages that were not in the
first extract, with a new 40-verse New Testament sample. Nothing here
was used to pick the detector.

| panel | languages | verses | score | real verses left alone | wrong verse | missing word | pasted neighbor | name/number | typo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first extract | 18 | 80 | 0.753 | 0.903 | 0.997 | 0.495 | 0.392 | 0.483 | 0.648 |
| new languages | 19 | 40 | 0.700 | 0.850 | 1.000 | 0.430 | 0.302 | 0.398 | 0.624 |

It did not fall to chance. Wrong-verse copies are still always caught.
The drop is the hard wrecks getting a bit harder, and more real verses
being flagged (one in ten on the first panel, about one in seven on the
new one).

High-resource languages sit near the bottom unless the translation
copies names and numbers the way Hindi (0.805) and Gujarati (0.845) do.
Spanish, German, Czech, and Central Kurdish are all about 0.65–0.67.
The best sparse languages on the new panel are Holiya (0.835) and
Western Apache (0.758). The weakest is Iatmul (0.616), where about one
real verse in three is flagged.

Per-language scores: [`saved/l0003-by-language.json`](saved/l0003-by-language.json)
and [`../gold-corruption-confirm-v1/l0003-by-language.json`](../gold-corruption-confirm-v1/l0003-by-language.json).
The language-profile chart is [`docs/gold-corruption-language-profile.svg`](../../docs/gold-corruption-language-profile.svg).

## What this is not

It is not a grade of a model translation. It does not say whether a
new draft is good. It only asks whether a finished published verse
was tampered with.

Wrong-verse copies are solved. Missing words, pasted neighbors, and
name/number swaps are still only partly caught. The next useful step
is a specialist for each of those three, then a combiner that does
not start flagging real verses.

Do not treat a 0.75 score as “three quarters of wrecks found.” The
average hides that typos are easier than pasted neighbors, and that
about one real verse in ten is still flagged.
