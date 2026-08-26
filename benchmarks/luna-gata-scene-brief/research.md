# Research contract: scene-brief span drafting

A fixed English source window around one Gata' verse did not help. Autopilot's
claim is different: construe the *scene* of a short span, then draft every
verse from that brief instead of wording by wording. This screen isolates that
claim. It does not run the product graph (window growth, summarize call,
verifiers, redraft, play/pause, steering).

## Decision

Decide whether a production drafter should add a scene-construal pass before
translating a span, or whether showing the same span sources in one few-shot
call is enough.

## Arms

All arms use exact `openai/gpt-5.6-luna`, reasoning disabled, and the same ten
approved Gata' examples retrieved once per span from the concatenated English
sources.

1. `cell_fewshot`: one verse, standard tagged translation. Editor default.
2. `span_fewshot`: one call drafts the whole three-verse span as JSON. Controls
   "the model just saw more verses."
3. `scene_brief`: one construe call over exactly those three English verses,
   rendered deterministically into a scene brief and ambiguity register, then
   one perform call for the span. No extra neighbor context.

Primary estimand: `scene_brief` minus `span_fewshot`, paired sentence chrF++
over the 24 verses, with a span-clustered bootstrap. Secondary: equal-span mean
of verse means (8 pairs), TER, `span_fewshot` minus `cell_fewshot`, prompt
tokens, cost, and manual review of whether a brief invented a reading the draft
then followed.

## Promising rule

Promising only if scene-brief exceeds span few-shot by at least +1.0 mean
chrF++, the span-clustered 95% interval is entirely positive, at least 6 of 8
spans improve, mean TER does not worsen, and manual review finds no major
invented-reading cascade. A pass still requires fresh multilingual
confirmation. chrF against one gold Bible can punish keeping an ambiguity open
or using an idiom the reference did not; that is a limitation, not a reason to
skip the screen.

## Leakage and ITT

Held-out Gata' text is absent from every prompt. Construe sees only the span's
English. Failed construe or unparseable span JSON scores the affected verses as
empty. Smoke is one span and is not merged into the estimate.

Frozen spans: JHN 8:48-50, LUK 22:69-71, ACT 15:31-33, EPH 4:2-4, EPH 4:6-8,
HEB 11:17-19, HEB 6:14-16, REV 9:13-15. The two Ephesians spans are
non-overlapping neighbors in one chapter; they were drawn independently.

## Outcome

Full run `20260826T043801Z-luna-gata-scene-brief-33eb3622` (2026-08-26, English→Gata',
exact `openai/gpt-5.6-luna` via Azure). Smoke
`20260826T043738Z-luna-gata-scene-brief-c6b61dde` is not in the estimate.

Scene brief 30.31 chrF++, span few-shot 33.59, cell few-shot 32.25. Primary
scene minus span is **-3.28** `[-5.19, -1.41]` verse-paired and
`[-6.33, -0.76]` span-clustered. 5/24 verses and 2/8 spans favor the scene
brief. TER is 3.28 worse. Cost $0.0336. The promising rule fails on every
clause.

**Decision:** do not ship Autopilot's construe-then-perform step on the strength
of this idea. Do not spend a multilingual confirmation or add verifiers on
these verses. Span-versus-cell (+1.34, CI crosses zero) remains unresolved.

Limitations: one language, chrF against one reference, no human adequacy
panel, no product verifiers or window growth. See [`result.md`](result.md).
