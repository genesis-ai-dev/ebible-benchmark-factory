# Explore-before-translating instruction result

Every mean gives each language equal weight.

| System | Macro chrF++ | Failures | Mean completed tools |
|---|---:|---:|---:|
| Standard project agent | 31.33 | 3/24 | 3.0 |
| Deliberate exploration agent | 38.59 | 3/24 | 5.8 |
| Raw Luna, full-corpus top ten | 42.81 | 0/24 | — |

Primary deliberate minus standard effect: +7.26 `[-19.01, +31.05]`.

The frozen rule requires at least +2 chrF++ and a positive lower bound.

Successful-session sensitivity (six languages): +10.03 `[+1.31, +20.24]`. This excludes the two languages whose opposite arms suffered session-level infrastructure failures and is not the primary result.
