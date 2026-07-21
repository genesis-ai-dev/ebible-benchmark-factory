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

The ten inherited prompts contain 44,255 Luna-tokenizer input tokens (Fable's
tokenizer reports more). At Fable's observed OpenRouter price, a clean judge
run is expected near $0.80 and should be reviewed if it exceeds $1.30. The
frozen Luna candidate generation cost was $0.104387.

## Execution correction before outcome inspection

The first attempt (`20260721T185629Z-fable-gata-source-judge-screen-c8b6e88b`)
inherited Luna's 32-token cap. Six calls returned a valid label, while four
exhausted the allowance without visible output. Four retries of each empty
response made the attempt cost $1.74054, above the stop boundary. No Fable
choice or candidate-quality comparison was inspected before this correction.

That attempt is excluded in full. A replacement kept every message and prompt
hash unchanged, raised only the completion ceiling to 256 (the cap used for
prior Fable translation benchmarks), and set retries to one. Run
`20260721T185810Z-fable-gata-source-judge-screen-777e18cd` returned nine valid
labels but one specific prompt again exhausted its allowance without visible
output. It cost $0.76075. No Fable choice text or candidate-quality comparison
was inspected before the second correction.

The 9/10 run is also excluded in full. Because the runner correctly refuses to
resume when a trial cap changes, the final clean design regenerates all ten
calls under a uniform 1,024-token ceiling and still permits only one attempt.
This ceiling bounds occasional hidden reasoning but does not alter prompt
content; every reconstructed prompt hash remains identical to the Luna parent.

## Result

The final uniform-cap run
`20260721T185916Z-fable-gata-source-judge-screen-5328bfcc` completed all ten
calls through Google with the exact requested model, normal stop reasons, and
no format repairs. It used 72,710 Fable prompt tokens, 839 completion tokens
(285 reported reasoning tokens), and cost $0.76905.

Fable selected a mean 33.72 chrF++, versus 33.44 for an exchangeable random
candidate: **+0.27**, unit-bootstrap CI `[-0.51, +1.08]`, with only 5/10
positive units. It was −0.55 versus candidate one `[-1.50, +0.24]`, matched
the oracle 2/10 times, MBR 1/10, and the longest candidate 3/10. It chose
candidate numbers 1/2/3 four, one, and five times.

Fable did recover +0.98 chrF on average over Luna's failed self-judge, driven
mostly by Revelation 11:2 and 18:17, but made worse choices on John 11:13 and
Acts 10:39 and tied Luna on five verses. The clean judge was 16.3 times the
cost of Luna's $0.04716 judge while remaining below candidate one and far below
the 34.97 oracle mean.

**Decision:** the screen fails the frozen promising rule on effect size,
interval, and positive-unit count. A stronger judge does not rescue this
three-candidate method on Gata'. Do not run a fresh confirmatory replication.
The next useful branch should change the information supplied to translation,
not spend more on candidate adjudication.

The two fully excluded Fable attempts cost $1.74054 and $0.76075. Total Fable
judge research spend was therefore $3.27034; the clean deployable workflow
cost remains $0.873437 including the one frozen candidate-generation stage.
