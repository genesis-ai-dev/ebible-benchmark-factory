# GPT-5.6 Luna language capability profile

Across 20 languages at 20 approved examples, Luna averaged 47.79 chrF++ `[39.62, 56.75]`.

## Written-resource tiers

| Tier | Languages | Mean chrF++ (95% CI) | Operational issues |
|---|---:|---:|---:|
| Sparse | 8 | 34.19 `[24.63, 45.24]` | 0/40 |
| Moderate | 6 | 57.92 `[47.06, 68.42]` | 0/30 |
| Broad | 6 | 55.79 `[38.82, 72.09]` | 0/30 |

Tier is a frozen Wikipedia/FLORES written-resource proxy, not measured model training exposure.

## Per-language profile

| Tier | Language | Mean chrF++ (95% verse-bootstrap CI) | Issues | Repairs | Cost | Flags |
|---|---|---:|---:|---:|---:|---|
| sparse | Assyrian Neo-Aramaic (`aii`) | 54.68 `[43.54, 67.04]` | 0/5 | 0/5 | $0.0338 | — |
| sparse | Gata' (`gaq`) | 38.31 `[30.69, 47.89]` | 0/5 | 1/5 | $0.0244 | — |
| sparse | Vwanji (`wbi`) | 37.28 `[33.13, 41.91]` | 0/5 | 0/5 | $0.0115 | — |
| sparse | Limbu (`lif`) | 36.24 `[27.04, 47.96]` | 0/5 | 0/5 | $0.0217 | — |
| sparse | Tzotzil (`tzo`) | 36.24 `[25.53, 46.30]` | 0/5 | 0/5 | $0.0160 | — |
| sparse | Martu Wangka (`mpj`) | 25.21 `[15.47, 33.52]` | 0/5 | 4/5 | $0.0150 | — |
| sparse | Usarufa (`usa`) | 23.72 `[18.82, 28.73]` | 0/5 | 0/5 | $0.0151 | — |
| sparse | Kaiwá (`kgk`) | 21.83 `[14.23, 26.57]` | 0/5 | 4/5 | $0.0156 | — |
| moderate | Tamil (`tam`) | 65.98 `[55.80, 72.77]` | 0/5 | 0/5 | $0.0110 | — |
| moderate | Swahili (`swh`) | 63.26 `[53.67, 74.39]` | 0/5 | 0/5 | $0.0092 | — |
| moderate | Haitian Creole (`hat`) | 58.65 `[51.97, 65.56]` | 0/5 | 0/5 | $0.0092 | — |
| moderate | Nepali (`npi`) | 54.73 `[43.63, 68.89]` | 0/5 | 0/5 | $0.0105 | — |
| moderate | Bengali (`ben`) | 53.74 `[41.55, 64.65]` | 0/5 | 0/5 | $0.0095 | — |
| moderate | Hausa (`hau`) | 51.18 `[32.40, 70.28]` | 0/5 | 0/5 | $0.0092 | — |
| broad | Russian (`rus`) | 77.90 `[62.72, 90.18]` | 0/5 | 0/5 | $0.0086 | — |
| broad | French (`fra`) | 72.72 `[61.19, 82.34]` | 0/5 | 0/5 | $0.0088 | — |
| broad | Indonesian (`ind`) | 61.16 `[56.34, 66.09]` | 0/5 | 0/5 | $0.0090 | — |
| broad | Japanese (`jpn`) | 52.16 `[34.27, 76.58]` | 0/5 | 0/5 | $0.0105 | — |
| broad | Modern Standard Arabic (`arb`) | 50.70 `[43.31, 58.09]` | 0/5 | 0/5 | $0.0155 | — |
| broad | Mandarin Chinese (`cmn`) | 20.11 `[15.10, 25.12]` | 0/5 | 0/5 | $0.0086 | — |

## Exploratory tier contrasts

| Contrast | chrF++ difference (95% CI) |
|---|---:|
| broad minus sparse | +21.60 `[+1.91, +40.71]` |
| broad minus moderate | -2.13 `[-20.62, +15.35]` |
| moderate minus sparse | +23.73 `[+13.66, +33.78]` |

## Execution

Exact model calls: 100/100; reasoning-token calls: 0; unusable calls: 0; format repairs: 9; reported cost: $0.2727.

## Claim boundary

Five shared Bible verses per language provide a broad failure and quality screen, not a precise language ranking. Cross-language chrF also reflects morphology, orthography, and the age/style of the single eBible reference. Tier associations are descriptive rather than causal.
