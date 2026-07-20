# Research contract: gold context cardinality

## Decision

How many globally retrieved, approved translation examples should an isolated-
verse production prompt include before the added prompt cost stops producing a
meaningful quality gain?

## Preregistered design

For each of 150 fresh held-out English-to-Swahili verses, branching BM25 runs
once against a fixed 619-verse approved pool and returns 50 gold source-target
pairs. The nine paired arms include the first 0, 1, 2, 5, 10, 15, 20, 30, or
50 pairs from that same ordered retrieval. Thus every larger context is an
exact nested prefix extension of the smaller context. The branching restart
budget is raised from the factory default of 3 to 50 so short query verses can
produce the full curve; this does not change an earlier prefix because the
restart limit is reached only after those results have already been selected.

Every example target is the aligned corpus gold translation. There are no raw
or drafted targets, no immediate passage context, and no generated text in any
prompt except the verse the model must produce. Target verse, model,
instruction, decoding parameters, and retrieval order are fixed across arms.
Randomized API call order is the only randomization after sampling.

The primary confirmatory contrast is `gold_10` minus `gold_00`: do the current
ten retrieved examples improve paired mean sentence chrF++ over no examples?
All counts versus zero are reported with Holm adjustment. Adjacent-count
contrasts describe marginal returns. Counts are also compared with `gold_50`;
a smaller arm is considered practically saturated only if the 95% bootstrap
lower bound for smaller-minus-50 exceeds -1.0 chrF++. Failure to meet that rule
is unresolved, not proof that more context helps. BLEU, TER, capped word edits,
prompt tokens, and reported cost are secondary outcomes.

## Data isolation

Retrieval uses the same frozen 619-item gold pool as the prior Silver Path and
passage-context studies. Evaluation excludes that entire pool and every draft-
bank, test, passage-window, and held-out target used by the prior draft-
contamination, passage-context prompting, and context-corrigibility runs. The
derived index lists and input artifact hashes are stored in `data/`.

This is a single English-to-Swahili, single-model cardinality curve. It tests
globally retrieved gold examples for isolated verses; it does not estimate
immediate historical context, drafted examples, recursive project growth, or
all languages and models.

## Execution log

- Date: 2026-07-20
- Full run ID: `20260720T182305Z-context-cardinality-fe801c06`
- Smoke run ID: `20260720T182032Z-context-cardinality-48a8b1d8`
- Model requested and returned for all rows: `qwen/qwen3.5-9b`
- Provider policy: OpenRouter throughput routing
- Providers across 1,350 retained rows: Venice 593, Together 498,
  SiliconFlow 135, Parasail 107, DeepInfra 17
- Sample: 150 paired held-out English-to-Swahili verses, nine calls per verse
- API attempts: 1,365 for 1,350 retained rows. Two responses exhausted four
  retries at the 200-token limit and were scored as empty.
- Output handling: 199 responses met the XML contract, 1,149 clean plain-text
  translations were recovered without retry, and two exhausted truncations
  failed. One otherwise retained `gold_10` response lacked finish metadata and
  ended mid-word; a strict normal-stop sensitivity excludes it.
- Usage: 2,011,214 prompt tokens and 67,994 retained completion tokens. Reported
  cost, including observed retry-attempt cost, was $0.2690.

## Result and product decision

Adding gold examples produced a large, monotonic improvement, with sharply
diminishing marginal returns after ten examples. The primary `gold_10` minus
`gold_00` effect was **+9.48 chrF++**, 95% bootstrap CI `[+7.83, +11.18]`,
n=150, Holm-adjusted p<0.001. This comfortably exceeds the preregistered
1-point practical threshold. Ten examples also reduced capped word edits by
2.53, CI `[-3.08, -1.99]`.

| Gold examples | Mean chrF++ | Effect versus zero (95% CI) | Mean prompt tokens |
|---:|---:|---:|---:|
| 0 | 39.00 | reference | 131 |
| 1 | 42.93 | +3.93 `[+2.47, +5.44]` | 239 |
| 2 | 44.86 | +5.86 `[+4.35, +7.39]` | 340 |
| 5 | 47.26 | +8.26 `[+6.71, +9.84]` | 609 |
| 10 | 48.49 | +9.48 `[+7.83, +11.18]` | 1,027 |
| 15 | 49.03 | +10.03 `[+8.32, +11.73]` | 1,471 |
| 20 | 49.60 | +10.60 `[+8.93, +12.29]` | 1,933 |
| 30 | 49.96 | +10.96 `[+9.20, +12.74]` | 2,874 |
| 50 | 50.51 | +11.51 `[+9.67, +13.41]` | 4,786 |

The first example added +3.93 chrF++, the second added another +1.93, examples
3-5 added +2.40, and examples 6-10 added +1.23; all four increments had
bootstrap intervals above zero. Each later adjacent increment was positive in
the observed mean but individually unresolved: 10-15 +0.54
`[-0.32, +1.40]`, 15-20 +0.57 `[-0.20, +1.36]`, 20-30 +0.36
`[-0.49, +1.23]`, and 30-50 +0.55 `[-0.42, +1.48]`.

Those unresolved adjacent steps do **not** mean that everything above ten is
useless. Accumulated from 10 to 50, the gain was +2.03 chrF++, CI
`[+0.83, +3.16]`, favoring 50. Nor did any smaller count meet the
preregistered 1-point saturation rule against 50: even 30 minus 50 had CI
`[-1.45, +0.41]`. The experiment therefore establishes diminishing returns
but does not establish a complete plateau within the tested range.

Operational sensitivities preserve the primary conclusion. Ten versus zero was
+9.22 `[+7.63, +10.81]` on 149 successful pairs, +9.29
`[+7.69, +10.90]` on 148 normal-stop pairs, +7.94
`[+5.19, +10.65]` on 55 same-provider pairs, and +9.32
`[+7.60, +10.93]` after provider adjustment.

### Decision

Use **ten gold examples as the cost-efficient knee**, not as a claimed quality
plateau. It captured 82% of the observed zero-to-50 chrF++ gain while using 21%
of the 50-example prompt tokens. If the product optimizes quality over prompt
cost and latency, 50 was the best tested arm and materially outperformed 10;
if prompt economy matters, ten remains a strong default. The 50-example arm
cost 4.35 times as much as the 10-example arm in this run ($0.0907 versus
$0.0209 across 150 translations).

The “knee” label is a post-hoc cost-quality interpretation, not a preregistered
statistical optimum. A universal default still needs confirmation on another
seed, model, and genuinely low-resource target language. The next focused
question is whether coverage-threshold retrieval can retain the quality of the
20-50-example arms while usually stopping closer to ten.
