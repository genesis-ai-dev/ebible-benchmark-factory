# Result: mandatory Terra draft revision

Telling Terra that every draft was guaranteed imperfect successfully broke the
previous all-`keep` behavior, but it did **not** improve measured translation
quality. The forced raw reviewer averaged 51.05 chrF++ and the forced corpus
agent averaged 51.05, both about 0.49 below the original 51.54 drafts. Their
uncertainty intervals span both modest harm and modest benefit.

![Mandatory Terra revision result](../../docs/terra-forced-postedit.svg)

## Result

| System | Equal-language chrF++ | Paired difference | Better / worse / unchanged |
|---|---:|---:|---:|
| Original top-ten Terra draft | 51.54 | — | — |
| Forced no-tools review | 51.05 | -0.50 `[-2.36, +1.52]` | 13 / 22 / 1 |
| Forced corpus agent | 51.05 | -0.49 `[-3.06, +2.06]` | 14 / 22 / 0 |

The corpus-agent-minus-raw assignment effect was +0.01 chrF++
`[-1.89, +1.65]`: effectively a tie. Five of twelve language means favored
each forced arm over the original; seven favored the original. The sparse-only
agent effect was -0.59 `[-3.06, +1.54]`, so there is no hidden low-resource
gain in this small panel.

These are single-reference chrF++ results, not bilingual human judgments.
Some legitimate corrections can lower reference overlap. Still, the paired
pattern gives no evidence that mandatory editing improved the drafts on
average, and 22 of 36 edits in each forced system reduced reference agreement.

## What the prompt changed

The conservative benchmark had returned all 36 drafts byte-for-byte. The new
instruction said every draft was guaranteed imperfect, required at least one
concrete repair, and prohibited arbitrary synonym swaps. The agent additionally
had to search each verse, inspect passage context and target concordances, and
record a specific defect with supporting corpus lines before translating.

That intervention worked behaviorally:

- the agent revised 36/36 drafts and recorded 36 valid `revise` decisions;
- the raw reviewer revised 35/36 drafts;
- five raw trials initially copied the draft, causing eight score-blind
  corrective continuations in total;
- one Martu Wangka trial still returned the identical draft five times.

The stubborn Martu Wangka cell failed the preregistered full compliance gate.
It remains recorded as a failure/noncompliance, but the assignment-effect
analysis scores the byte-identical provider output it actually returned rather
than the harness's empty failure sentinel. Consequently, the complete
agent-minus-original comparison is cleaner than the agent-minus-raw comparison.

## Integrity and operations

All 12 agent projects completed; two required one structural retry. Every
project produced valid defect evidence, ran the three required top-ten
searches, averaged four search invocations and 7.58 tool calls, and had no
reference leaks, input mutations, or command-policy violations. The final raw
run cost $0.09461 and averaged 1,973 prompt tokens per trial after retry
accounting. Agent projects averaged 67.3 seconds and 336,518 reported input
tokens per three-verse language project; Codex-app model use had no incremental
charge in this setup.

## Decision

Do not make “the draft is guaranteed wrong, so change it” the production
default. It solves anchoring by replacing it with forced-edit pressure, and the
extra corpus research did not rescue the average outcome.

The better next design is still a separated critic and judge: require a critic
to construct an evidence-backed challenger for every draft, then let an
independent judge keep the original or select the challenger. That forces
defect discovery without forcing a possibly harmful final change. A claim
about the new method should use a fresh panel because this 36-item panel has
now informed multiple prompts.
