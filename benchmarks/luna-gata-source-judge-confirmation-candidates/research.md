# Research contract: Gata' source-judge confirmation, candidate stage

The Usarufa source-grounded judge passed its exploratory rule, but its candidate
gold outcomes existed before the method was proposed. This stage creates a
fully unseen candidate set in Gata', a sparse-resource Austroasiatic language
written in Odia script.

Ten source-only-selected verses—two from each New Testament genre stratum—are
disjoint from the 600 approved examples, every prior evaluation file in the
repository, and normalized source duplicates. Each receives three independent
exact-prompt Luna calls with the ordinary 20 approved gold examples. Reasoning
is disabled, temperature is omitted, and the non-Latin completion cap is 768.

The critical outcome-blind sequence is fixed:

1. Commit this candidate design.
2. Generate all 30 candidates.
3. Without reading candidate gold scores, hash the result and freeze the exact
   balanced source-grounded judge prompts.
4. Run ten judge calls.
5. Only then evaluate choices against gold and inspect translations.

No candidate result is interpreted at this stage.

## Operational outcome before judge freeze

All 30 calls returned target text. One Acts 10:39 completion placed its full
translation immediately before an empty `<translation></translation>` pair,
which the original parser scored as empty. Before inspecting any gold score,
the generic parser was amended to recover non-whitespace outer text when the
only requested tag body is empty. The raw output, prompt, trials file, recovery
rule, and recovered text are frozen in `data/format_recovery.json`. No retry or
candidate replacement is used.
