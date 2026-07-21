# Research contract: Fable as a Gata' candidate judge

## Question

Luna's source-grounded self-judge improved a frozen Usarufa screen but failed
the outcome-blind Gata' confirmation. Is candidate adjudication itself weak,
or is exact Luna unable to evaluate small adequacy differences in a truly
low-resource language?

This bounded screen changes only the judge model to exact Claude Fable 5. The
ten prompts—including approved examples, English source, three candidate
translations, A/B/C order, rubric, and output contract—are reconstructed from
the hashed Luna judge run and must retain the same prompt hash. Candidates are
not regenerated. Fable uses `low`, its minimum supported reasoning effort;
OpenRouter rejects reasoning-off requests for this model.

## Evidential status

This is an explicitly post-hoc exploratory screen. Candidate scores and the
failed Luna choices were inspected before Fable was selected. The frozen
effect rule is useful as a screening threshold, but even a passing result must
be confirmed on fresh candidates in another outcome-blind run.

## Frozen rule and cost

Call the direction promising if Fable exceeds the expected exchangeable
single-candidate draw by at least +0.75 chrF++, the 95% unit-bootstrap interval
is positive, at least 7/10 units improve, it chooses the longest candidate no
more than 6/10 times, and manual review finds no obvious repetitive or major
semantic regression. Report candidate-one, Luna judge, oracle, MBR, longest,
and cost diagnostics regardless of outcome.

The ten inherited prompts contain 44,255 input tokens. At Fable's observed
OpenRouter price, judge cost is expected near $0.47 and should be reviewed if
it exceeds $0.65. The frozen Luna candidate generation cost was $0.104387.
