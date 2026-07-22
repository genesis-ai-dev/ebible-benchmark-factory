# Research contract: prompted Luna versus explore-first Luna agent

The prior eight-language result suggested that forcing Luna to inspect passage
context, likely parallels, and target-language concordances may improve beyond
raw Luna given the same full-corpus top ten. Its repaired-panel estimate was
+3.64 chrF++ `[-0.11, +7.47]`, but the verses had already been observed and the
clean panel depended on post-hoc retries.

This is the fresh-verse confirmation. It compares only the two systems needed
for the production decision: raw Luna with deterministic full-corpus retrieval,
and Luna inside the explore-first Codex project. The panel uses three new shared
verses in twelve languages: all eight sparse written-resource languages, two
moderate languages, and two broad languages. The higher tiers provide a sanity
check on whether the effect is limited to sparse settings; the study is weighted
toward the intended low-resource use case.

The primary estimand gives every language equal weight. The confirmation rule
is an agent-minus-prompted gain of at least +2 chrF++ with a positive
language-clustered 95% lower bound. Tier estimates and resource gradients are
secondary. The resource labels are a written-resource proxy, not knowledge of
model training exposure.

A single automatic retry is frozen in advance for structural session failures
only. It cannot be triggered by translation quality, chrF++, tool count, or the
contents of the evidence record. This prevents transient Codex failures from
creating another post-hoc repaired panel while avoiding outcome-based resampling.

Even a positive automatic-metric result remains a screening result. The largest
language-level disagreements should receive blinded bilingual accept/revise
review before production adoption.
