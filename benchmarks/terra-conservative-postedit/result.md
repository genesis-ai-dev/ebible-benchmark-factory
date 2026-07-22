# Result: conservative draft-aware Terra post-editing

The conservative prompt successfully eliminated gratuitous agent rewrites, but
it also eliminated every opportunity to improve. Across the frozen 36
translations, the original Terra draft, a no-tools Terra review, and a staged
Terra agent with full-corpus research all scored 51.54 chrF++. Both reviewers
returned all 36 drafts byte-for-byte.

![Conservative Terra post-edit result](../../docs/terra-conservative-postedit.svg)

## Result

| System | Equal-language chrF++ | Changed drafts | Difference from baseline |
|---|---:|---:|---:|
| Original top-ten Terra draft | 51.54 | — | — |
| Conservative no-tools review | 51.54 | 0/36 | 0.00 `[0.00, 0.00]` |
| Conservative corpus agent | 51.54 | 0/36 | 0.00 `[0.00, 0.00]` |

The research-specific agent-minus-no-tools effect was also exactly 0.00. Every
language and written-resource tier tied because every final string was
identical.

## What happened

The new prompt fixed the clearest flaw in the previous benchmark: the agent saw
the exact draft it was meant to beat, received the draft and top ten again at
the final turn, and was instructed to change text only for a concrete defect
supported by the source and corpus. The evidence gate required a keep/revise
decision for every verse.

Terra complied too literally. It recorded 36 `keep` decisions and zero
`revise` decisions. Its evidence files contained semantic completeness checks
and cited corpus lines, but it did not identify a single draft-level defect.
The no-tools reviewer independently behaved the same way in the frozen full
run.

The Assyrian smoke is a useful stochastic footnote rather than part of the
primary estimate: its no-tools reviewer made one tiny orthographic change that
improved that verse by +3.49 chrF++, while the agent kept it. In the subsequent
frozen full run, the no-tools arm kept that draft and all others unchanged.

## Integrity and operations

The full run passed every gate:

- 36/36 no-tools reviews and 12/12 agent projects completed without failure;
- all 12 agent evidence records were valid and all 36 decisions matched the
  final byte-level behavior;
- every required retrieval line was searched;
- there were no retries, reference leaks, input mutations, or command-policy
  violations.

The agent averaged 6.83 tool calls, 4.0 search invocations, 62.2 seconds, and
261,575 reported input tokens per three-verse project. The 36 no-tools calls
cost $0.16700; including the three-call smoke, paid API spend was $0.20112.
The Codex-app agent sessions had no incremental model charge under the test
setup.

## Interpretation and next prompt

Draft awareness was the right correction, but “presumptively correct” created
an anchoring failure: the model verified the draft instead of trying to falsify
it. More generic exhortations to explore are unlikely to solve that.

The next promising design is a separated critic and judge:

1. An adversarial critic must identify the weakest span in every draft and
   construct one minimal evidence-backed challenger, even if it ultimately
   believes the draft is better.
2. A conservative judge then compares the frozen draft and challenger against
   the English semantics and cited target-corpus lines, choosing one without a
   requirement to revise.

That design forces defect discovery without forcing the final editor to make a
change. It should be evaluated on a fresh panel after prompt development,
because this same panel has now informed both agent-prompt variants.
