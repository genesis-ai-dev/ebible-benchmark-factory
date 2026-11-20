# Confirmation panel: 20 languages x 5 held-out verses, k=10, temperature 0

Same 20 languages as `luna-language-profile` (13 families, 10 scripts, six
macroareas; 8 sparse / 6 moderate / 6 broad written-resource tiers), but 100
distinct held-out English sources: each language gets one verse from each of
five New Testament genre strata, never shared across languages, and every
evaluation index used by any earlier benchmark is excluded. Retrieval and
prompt format match the eight-language panel (BranchingBM25, 10 approved gold
examples, 600-verse pool, frozen 256/768 answer caps). The harness reserves
2048 reasoning tokens above the answer cap and every arm requests
temperature 0. OpenRouter lists no temperature support for the OpenAI GPT-6
and GPT-5.6 models, so for them the parameter is likely dropped.

Claude Fable 5.1 runs from the sibling `confirmation-panel-k10-fable51` with
byte-identical prompts so its cost could be gated on measured token counts.

```bash
python benchmarks/confirmation-panel-k10/prepare_data.py benchmarks/confirmation-panel-k10
python -m ebiblebench.cli run benchmarks/confirmation-panel-k10 --yes
python -m ebiblebench.cli run benchmarks/confirmation-panel-k10-fable51 --yes
python benchmarks/confirmation-panel-k10/analyze.py \
  benchmark_results/confirmation-panel-k10/20261008T003157Z-141f237d \
  benchmark_results/confirmation-panel-k10-fable51/20261008T003355Z-0037d31e \
  --out benchmark_results/confirmation-panel-k10/20261008T003157Z-141f237d
```

## Result (2026-10-08)

| Model | chrF++ [95% CI] | Cost / 100 verses | Latency median / p90 |
|---|---|---:|---|
| Claude Fable 5.1 | 56.04 [47.88, 64.63] | $2.450 | 5.6 / 9.2 s |
| GPT-6.1 Sol | 50.90 [43.83, 58.46] | $0.356 | 2.6 / 4.9 s |
| Gemini 3.8 Flash | 47.91 [41.62, 54.28] | $0.204 | 2.5 / 6.7 s |
| GPT-5.6 Luna (default) | 44.48 [38.04, 51.27] | $0.036 | 1.4 / 2.4 s |
| GPT-6 Luna | 44.17 [38.15, 50.36] | $0.017 | 1.5 / 3.1 s |

No failures in 500 calls. Versus GPT-5.6 Luna: Fable 5.1 +11.56 [+8.15,
+15.87], Sol 6.1 +6.42 [+3.79, +9.41], Gemini 3.8 Flash +3.43 [+0.50,
+6.16], GPT-6 Luna −0.31 [−2.35, +1.64]. Fable 5.1 beats Sol 6.1 by +5.14
[+2.42, +8.39] overall, but on the eight sparse languages only by +2.23
[−0.74, +5.82]; most of its lead is in broad-resource languages (68.7 vs 59.7),
where memorized published Bibles may inflate reference agreement. Full tables
are in `confirmation-report.md` next to the run.
