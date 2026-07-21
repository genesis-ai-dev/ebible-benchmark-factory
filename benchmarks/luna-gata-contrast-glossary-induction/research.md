# Research contract: attested contrast-glossary induction

The complete WITH/WITHOUT contrast prompt failed. This post-hoc development
stage tests a narrower mechanism without looking at a new translation outcome:
use the same frozen, source-only-selected evidence to propose three compact
terminology entries per held-out source.

Luna sees the later English source for sense context and the three frozen
contrast pairs, but never the held-out Gata' reference. For each focus it must
copy a short contiguous span exactly from that pair's approved WITH
translation, or emit `SKIP`. Deterministic code will then require all three of:

1. a well-formed numbered row;
2. literal containment after NFC normalization in the corresponding approved
   WITH translation;
3. at most eight whitespace-delimited words and 80 characters.

Nothing is inferred from target tokens during pair selection, and the filter
does not tokenize the Odia-script target. This is an artifact-generation stage,
not a translation benchmark; the generic runner's chrF/BLEU/TER scores compare
glossary text with a verse and are deliberately meaningless. The accepted
artifact and its generation-run hash must be frozen before constructing the
separate paired translation comparison.

Ten exact-Luna calls use reasoning off and temperature omitted. They are
expected to cost about $0.05 with a $0.10 stop-and-review ceiling.

## Result

Run `20260721T192156Z-luna-gata-contrast-glossary-induction-76084efc`
completed all ten calls for $0.018763. Luna proposed 28 forms and skipped two;
all 28 passed the frozen compact literal-span filter, and all were also absent
from their paired negative target as a diagnostic. The artifact was frozen at
SHA-256 `7ff26d1ee1d09809c428e9ff057cbf2711a24da2bccf3a7372b6d7c5382ce7d8`
before any glossary-assisted translation call. These counts measure artifact
provenance, not semantic correctness or translation quality.
