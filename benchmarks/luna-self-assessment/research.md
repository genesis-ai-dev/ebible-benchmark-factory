# Research contract: Luna translation self-assessment

This benchmark asks whether Luna can estimate the quality of the translation
it just generated. Forty calls cover eight sparse-resource languages and five
shared source verses. Every call inherits the exact twenty approved examples
and user message from the frozen Luna language profile. The system contract is
changed only to require the translation first, followed by:

```text
<quality_score>INTEGER FROM 0 TO 100</quality_score>
<needs_review>true OR false</needs_review>
```

The score is defined as Luna's estimated probability that a fluent bilingual
reviewer would accept the translation without a meaning-changing correction.
The review flag must be true exactly below 70. The held-out reference is never
shown, and Luna is forbidden to revise after emitting its score.

The primary test is rank correlation between the score and held-out sentence
chrF++. Because a model could merely know that Usarufa is harder than Gata', a
second required test centers scores and chrF within each language. Uncertainty
uses a two-way blocked bootstrap over languages and the five shared verses.
Negative TER, review-flag triage, schema validity, and translation-quality
change relative to the stored parent prompt are secondary checks. chrF and TER
are imperfect reference-agreement proxies, so the largest score/quality
mismatches also require manual inspection.

A useful per-output estimator requires at least 36/40 valid schemas, overall
Spearman at least 0.30 with a positive 95% lower bound, within-language
Spearman at least 0.20 with a positive lower bound, score-versus-negative-TER
Spearman at least 0.20, and no more than a 1.0 mean chrF++ loss from adding the
schema. If only cross-language correlation succeeds, the result is a language
difficulty prior—not evidence that Luna recognizes whether a particular
translation is good.
