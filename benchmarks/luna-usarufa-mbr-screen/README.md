# Luna Usarufa chrF-MBR discovery screen

This offline screen applies reference-free minimum-Bayes-risk selection to
three preexisting, exact-prompt Luna baseline draws per verse.

```bash
PYTHONPATH=src python benchmarks/luna-usarufa-mbr-screen/analyze.py
```

It found +1.88 mean chrF++ over the expected single-draw candidate and selected
the gold-best draw on 9/10 units. Because the selector was chosen after these
outputs existed, this is discovery evidence only; the next benchmark uses new
verses and a frozen selector.
