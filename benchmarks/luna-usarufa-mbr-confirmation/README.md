# Fresh Luna Usarufa chrF-MBR confirmation

This benchmark generates three exact-prompt Luna candidates for each of twelve
new Usarufa verses, then selects one using reference-free chrF-MBR consensus.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
python -m ebiblebench.cli validate benchmarks/luna-usarufa-mbr-confirmation
python benchmarks/luna-usarufa-mbr-confirmation/audit_design.py
python -m ebiblebench.cli run benchmarks/luna-usarufa-mbr-confirmation \
  --results-root benchmark_results --workers 24 --provider-sort throughput --yes
PYTHONPATH=src python benchmarks/luna-usarufa-mbr-confirmation/analyze.py \
  benchmark_results/<run-id>
```

The selector and all split/provenance hashes are frozen before the 36 calls.
See `research.md` for the preregistered decision rule.

## Result

The numeric effect replicated (+1.51 chrF++, CI `[+0.90, +2.21]`, 11/12
positive), but the mechanism did not. MBR chose the longest candidate on 9/12
units; a longest-output control produced +1.45, and the selected Revelation
19:4 output was visibly repetitive. The manual safeguard therefore rejects
the selector as a quality improvement. All calls succeeded and cost $0.082153.
