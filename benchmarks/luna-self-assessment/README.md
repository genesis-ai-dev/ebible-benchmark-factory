# Luna translation self-assessment

This 40-call multilingual benchmark asks Luna to translate with twenty approved
examples, then emit a `quality_score` and deterministic `needs_review` flag.

```bash
export EBIBLE_CORPUS_DIR=/path/to/ebible/corpus
export PYTHONPATH=src
python3 benchmarks/luna-self-assessment/audit_design.py
python3 -m ebiblebench.cli run benchmarks/luna-self-assessment \
  --results-root benchmark_results --workers 40 --provider-sort throughput --yes
python3 benchmarks/luna-self-assessment/analyze.py benchmark_results/<run-id>
python3 benchmarks/luna-self-assessment/plot.py \
  benchmark_results/<run-id>/self_assessment_analysis.json
```

See `research.md` for the score definition, blocked analysis, and distinction
between language-level confidence and per-output discrimination.

## Result

All 40 calls returned valid schemas. Luna's score correlated with held-out
chrF++ across the mixed-language batch (Spearman 0.62, blocked 95% interval
`[0.12, 0.89]`), and review-flagged translations averaged 28.03 chrF++ versus
40.52 when unflagged. However, the language-centered correlation was only 0.36
`[-0.43, 0.79]`, so the preregistered per-output rule did not pass.

![Luna self-assessment scores compared with held-out translation quality](../../docs/luna-self-assessment.svg)

The full interpretation, triage diagnostics, and manual mismatch inspection
are in [`result.md`](result.md). Raw evidence is preserved in
[`benchmark_results/20260721T211432Z-luna-self-assessment-db6c270a`](../../benchmark_results/20260721T211432Z-luna-self-assessment-db6c270a).
