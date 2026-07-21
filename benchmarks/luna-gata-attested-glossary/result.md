# Luna Gata' attested-glossary result

Run: `20260721T192607Z-luna-gata-attested-glossary-fc7f7f21`

| Measure | Result |
|---|---:|
| Fresh gold-20 mean chrF++ | 39.24 |
| Attested-glossary mean chrF++ | 37.32 |
| Glossary minus baseline | -1.92 |
| 95% unit-bootstrap interval | [-5.67, +1.66] |
| Positive units | 5 / 10 |
| TER improvement | -4.83 `[-12.36, +1.83]` |
| Mean prompt tokens, baseline / glossary | 3,844 / 3,976 |
| Translation-run cost | $0.061775 |
| Full workflow cost including induction | $0.080538 |

All 20 exact GPT-5.6 Luna calls succeeded with reasoning disabled. Four needed
tag-format repair only. The compact treatment added just 133 mean prompt
tokens, compared with roughly 1,403 for the failed complete-pair treatment, but
it still failed every frozen quality rule.

Manual inspection identifies a deeper problem than prompt size. Literal target
attestation establishes provenance but not source sense or reusable morphology.
The glossary mapped `kept` from a passive imprisonment context, `away` from
`carried away`, and `evil` from `evil age`; Luna then used those context-bound
forms in semantically different clauses. Other entries copied inflected forms
that did not fit the held-out syntax. These are major semantic/grammatical
regressions rather than a reference-metric artifact.

This rejects single-pair attested glossary hints. The next defensible mechanism
must require repeated target-side differential evidence across several source
occurrences and controls, so that a candidate represents a stable corpus signal
rather than one context-specific word sense or inflection.
