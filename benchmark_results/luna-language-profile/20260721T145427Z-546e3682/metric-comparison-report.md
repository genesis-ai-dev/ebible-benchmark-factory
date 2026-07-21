# Post-hoc metric comparison

MetricX-24-QE reverses the Mandarin diagnosis: Mandarin ranks 2 of 20 with 2.84 predicted error (lower is better), versus last under all three reference-overlap metrics.

The stored default-tokenizer Mandarin BLEU is 0.00. Rescoring the same outputs with SacreBLEU's Chinese tokenizer raises it to 24.91; no translation changed. TER likewise uses surface edits and gives Mandarin 100.00.

| Tier | MetricX-QE error ↓ | chrF++ ↑ | BLEU ↑ | TER ↓ |
|---|---:|---:|---:|---:|
| Sparse | 14.48 | 34.19 | 7.35 | 86.71 |
| Moderate | 3.98 | 57.92 | 25.30 | 56.42 |
| Broad | 3.63 | 55.79 | 28.82 | 60.56 |

| Tier | Language | MetricX-QE ↓ (rank) | chrF++ ↑ | BLEU ↑ | TER ↓ |
|---|---|---:|---:|---:|---:|
| broad | French (`fra`) | 2.67 (1) | 72.72 | 53.43 | 32.86 |
| broad | Mandarin Chinese (`cmn`) | 2.84 (2) | 20.11 | 0.00 | 100.00 |
| broad | Indonesian (`ind`) | 3.14 (3) | 61.16 | 25.75 | 46.64 |
| moderate | Tamil (`tam`) | 3.42 (4) | 65.98 | 21.21 | 55.39 |
| broad | Japanese (`jpn`) | 3.44 (5) | 52.16 | 20.00 | 80.00 |
| moderate | Bengali (`ben`) | 3.50 (6) | 53.74 | 15.68 | 59.43 |
| moderate | Haitian Creole (`hat`) | 3.61 (7) | 58.65 | 29.86 | 49.14 |
| moderate | Swahili (`swh`) | 3.94 (8) | 63.26 | 36.39 | 52.31 |
| moderate | Hausa (`hau`) | 4.40 (9) | 51.18 | 27.69 | 67.62 |
| broad | Modern Standard Arabic (`arb`) | 4.44 (10) | 50.70 | 13.94 | 76.38 |
| moderate | Nepali (`npi`) | 4.98 (11) | 54.73 | 20.98 | 54.66 |
| broad | Russian (`rus`) | 5.21 (12) | 77.90 | 59.81 | 27.50 |
| sparse | Vwanji (`wbi`) | 7.84 (13) | 37.28 | 4.89 | 93.42 |
| sparse | Assyrian Neo-Aramaic (`aii`) | 8.55 (14) | 54.68 | 21.05 | 61.40 |
| sparse | Tzotzil (`tzo`) | 13.90 (15) | 36.24 | 10.06 | 79.43 |
| sparse | Martu Wangka (`mpj`) | 13.95 (16) | 25.21 | 1.75 | 98.26 |
| sparse | Limbu (`lif`) | 14.57 (17) | 36.24 | 6.30 | 90.29 |
| sparse | Kaiwá (`kgk`) | 16.25 (18) | 21.83 | 2.66 | 91.88 |
| sparse | Gata' (`gaq`) | 19.70 (19) | 38.31 | 9.68 | 81.24 |
| sparse | Usarufa (`usa`) | 21.05 (20) | 23.72 | 2.42 | 97.77 |

## Interpretation boundary

This is a post-hoc rescore of unchanged outputs, not a new translation run. MetricX-QE uses only source and candidate, so it is not penalized for divergence from a single reference. Its Mandarin result is substantially more credible than BLEU/TER here because Chinese is represented in modern MT metric evaluations. MetricX is not validated for several languages in the sparse tier, so those scores remain screening evidence and require bilingual human review.
