# Research note: three-draw chrF-MBR discovery screen

## Motivation and method

Repeated baseline calls from three earlier experiments happen to provide three
independent Luna outputs for each of the exact same ten prompts. This permits a
free screen of minimum-Bayes-risk selection. For each candidate, treat the
other two candidates as pseudo-references and compute its mean sentence
chrF++ utility. Select the candidate with the highest mean. No gold reference,
English source, target dictionary, language model, or language-specific rule
participates in selection.

The comparator is each unit's mean gold chrF++ over its three candidates: the
conditional expected quality of choosing a single draw uniformly at random.
This is more stable than privileging one chronologically arbitrary call. A
simple longest-candidate selector is a negative diagnostic for length bias.

## Discovery result

All prompt hashes and exact model settings matched. The three draw means were
27.96, 27.04, and 28.21 chrF++; their expected-single-draw mean was 27.74.
Reference-free chrF-MBR selected 29.61, a **+1.88** change with a verse-level
bootstrap interval of `[+1.32, +2.45]`. It improved all ten units relative to
their within-unit draw mean and selected the gold-best candidate on 9 of 10.
The oracle best-of-three mean was 29.66. Selecting the longest candidate gained
only +0.62, so the screen is not explained by length alone.

This is striking but post-hoc discovery: the method was inspected after these
outputs existed. It must be frozen and tested on new verses before any claim of
improvement. Three Luna calls also cost roughly three times one call, so a
confirmation must report the quality-cost tradeoff explicitly.
