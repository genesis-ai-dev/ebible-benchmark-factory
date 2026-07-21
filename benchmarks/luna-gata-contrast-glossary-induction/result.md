# Gata' contrast-glossary induction result

Run: `20260721T192156Z-luna-gata-contrast-glossary-induction-76084efc`

All ten exact GPT-5.6 Luna calls succeeded with reasoning disabled and no format
repairs. The stage cost $0.018763. Of 30 focus rows, Luna emitted 28 candidate
forms and two `SKIP`s. All 28 candidates passed the frozen compact literal-span
filter; as an additional diagnostic, every accepted form was absent from its
matched negative translation.

The deterministic artifact is `data/attested_glossary.json`, whose SHA-256 is
`7ff26d1ee1d09809c428e9ff057cbf2711a24da2bccf3a7372b6d7c5382ce7d8`.
It records the induction trials hash, evidence hash, proposals, acceptance
status, and pair indices. This stage makes no translation-quality claim. Its
only outcome is a frozen input for the separately preregistered paired screen.
