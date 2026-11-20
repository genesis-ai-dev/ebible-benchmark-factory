# Result: four Jev identity screens

Smoke runs are excluded. All full calls were `jev-1.13.0`. No empties.

| Screen | Fitness | 95% CI | Keep / leave-alone | Catch | Promising |
|---|---:|---|---:|---:|---|
| **Wrong language (confirm)** | **1.00** | **[0.94, 1.00]** | **32/32 clean** | **32/32 swaps** | **yes** |
| Example gate | 0.77 | [0.70, 0.84] | keep 0.93 | mismatch 0.38, wrong-lang 1.00 | no |
| Name present | 0.83 | [0.69, 0.95] | gold 0.97 | swap 0.69 | no |
| Near-clone | 0.61 | [0.52, 0.71] | farthest 0.83 | closest 0.40 | no |

**Wrong language** is a disjoint confirmation of the earlier diagnostic.
Same eight languages, new verses. Refuse to insert a draft that is not
the project language.

**Example gate** keeps real approved pairs and drops other-language
pairs. It does not catch a same-language mismatched pair (English from
one verse, translation from another). Do not use it as a relevance
filter.

**Name present** almost never flags real gold. It misses about a third
of name swaps. Below the 0.80 catch bar.

**Near-clone** cannot tell the closest 8-draw pair from a different
sentence. Do not use it to hide duplicates.

Runs: `20260917T193721Z-luna-jev-wrong_language-jev`,
`20260917T193739Z-luna-jev-example_gate-jev`,
`20260917T193813Z-luna-jev-paraphrase-jev`,
`20260917T193835Z-luna-jev-entity-jev`.
