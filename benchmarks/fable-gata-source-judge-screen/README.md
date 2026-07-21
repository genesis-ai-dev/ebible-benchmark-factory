# Fable Gata' source-judge screen

This post-hoc, 10-call experiment asks exact Claude Fable 5 to choose among
the same three frozen Luna candidates used in the failed Gata' self-judge
confirmation. Every prompt is byte-identical to the Luna judge parent; only
the requested model and its minimum supported reasoning effort change.

The first attempt's inherited 32-token ceiling caused four empty responses;
the uniform 256-token retry left one empty response. Both attempts are excluded
in full. The committed final design uses a uniform 1,024-token ceiling and one
attempt per item; prompts remain byte-identical to the parent.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src
python3 benchmarks/fable-gata-source-judge-screen/audit_design.py
python3 -m ebiblebench.cli run benchmarks/fable-gata-source-judge-screen \
  --results-root benchmark_results --workers 10 --provider-sort throughput --yes
python3 benchmarks/fable-gata-source-judge-screen/analyze.py \
  benchmark_results/<run-id>
```

See `research.md` for the frozen design, cost bound, and evidential disclaimer.

## Result

The final clean run completed 10/10 calls. Fable improved over an exchangeable
candidate by only +0.27 chrF++ (`95% CI [-0.51, +1.08]`; 5/10 positive), so it
fails the exploratory rule. It cost $0.76905 for judging alone and was −0.55
versus always taking candidate one. See `result.md` for the full comparison.
