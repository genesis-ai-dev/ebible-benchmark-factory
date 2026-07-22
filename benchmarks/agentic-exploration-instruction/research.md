# Research contract: deliberate project exploration

The first agentic benchmark showed that raw Luna could reproduce nearly all of
the project agent's gain when given the same full-corpus retrieval results. Its
traces also showed shallow and inconsistent additional exploration: completed
tool calls ranged from two to eight per successful language project, and Limbu
stopped after reading instructions and running the required BM25 searches.

This follow-up tests the remaining prompt-level hypothesis. Both arms receive
the same full masked corpus, search implementation, three target verses, model,
reasoning setting, tools, and isolation policy. The standard arm repeats the
original project instruction. The treatment must inspect passage context,
likely parallels, and target-language concordances; compare evidence; run a
semantic completeness check; and record compact process evidence before
returning translations.

The primary estimand is deliberate minus standard equal-language mean chrF++,
with a hierarchical paired bootstrap over eight languages and three verses.
The practical rule requires +2 chrF++ and a positive 95% lower bound. Raw Luna
with the same full-corpus top ten is a secondary anchor. Tool use and evidence
compliance are manipulation checks, not translation outcomes.

This is exploratory because it reuses verses whose earlier agent outputs have
already been observed. A positive result would require confirmation on fresh
languages and verses, ideally with bilingual accept/revise judgments. A null
result would reject this particular forced-exploration protocol, not all
possible agentic translation workflows.

## Outcome

The behavioral manipulation worked: in the repaired eight-language diagnostic,
the treatment averaged 6.6 completed tools versus 3.4 for standard and 52.8
versus 26.1 seconds. It also produced a promising +6.90 chrF++ over standard
`[-0.69, +15.81]` and +3.64 over raw full-corpus retrieval replay
`[-0.11, +7.47]`. Six of eight language means favored treatment in both
contrasts.

The frozen primary rule did not pass because one session failed in each arm in
different languages. Excluding both affected language pairs gives +10.03
`[+1.31, +20.24]` over six languages; the exact one-time retry gives the
eight-language values above. Both are labeled sensitivities rather than a new
primary result. See [`result.md`](result.md) for the complete interpretation,
manual inspection, and next-study recommendation.
