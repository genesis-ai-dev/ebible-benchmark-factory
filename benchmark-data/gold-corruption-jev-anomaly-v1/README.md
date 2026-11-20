# Gold-corruption Jev anomaly slice v1

Frozen 128-unit screen for gold-blind wreck detection. Parent is
`gold-corruption-confirm-v1` (languages unused when L0003 was chosen).
Do not regenerate.

Eight Latin-script languages, four shared NT verses, four labels: human,
omit, char_edit, and a same-script wrong-language swap (next language's
gold for the same verse). Examples are eight other published pairs; all
40 confirm evaluation verses are excluded from that pool.

`gold_for_scoring_only` is for leakage tests. Detectors may not read it.
`l0003_flag` is the frozen no-model baseline on that unit.

```bash
PYTHONPATH=src python3 benchmark-data/gold-corruption-jev-anomaly-v1/freeze.py
```
