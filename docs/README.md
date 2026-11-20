# Docs

- [`report.html`](report.html): the shareable results report. Self-contained;
  open it in a browser. Generated, do not edit by hand.
- [`report.template.html`](report.template.html): the report's layout and
  chart code. Edit this, then rebuild.
- [`data/results.json`](data/results.json): every number in the report.
  Generated.
- [`model-panel.svg`](model-panel.svg): the chart in the top-level README.
  Generated.
- [`research-log.md`](research-log.md): the full narrative record.
- Other `.svg` and `.png` files are figures referenced by the research log and
  by individual benchmark records.

Rebuild the generated files with `python scripts/build_report.py`. It reads
only stored artifacts and makes no model calls.
