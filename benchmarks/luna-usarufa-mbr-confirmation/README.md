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
