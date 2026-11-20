# Result: Jev wreck flagger

Run: `20260917T182353Z-luna-jev-anomaly-jev`

The preregistered intact-Noul is a hair-trigger alarm, not a gate. It
catches wrecks because it flags almost everything, including published
gold. Same-script wrong language is the one check that actually works.

Smoke `20260917T182348Z-luna-jev-anomaly-smoke` is not in the estimate.
All 128 full calls were `jev-1.13.0`. No empties. About 216k input
tokens, roughly $0.01.

| Detector | Fitness | 95% CI | Clean left alone | Omit | Typo | Wrong lang |
|---|---:|---|---:|---:|---:|---:|
| Always flag | 0.75 | — | 0.00 | 1.00 | 1.00 | 1.00 |
| **Jev intact < 0.5 (primary)** | **0.77** | **[0.70, 0.83]** | **0.22** | **0.94** | **0.94** | **1.00** |
| L0003 | 0.52 | [0.41, 0.62] | 0.84 | 0.28 | 0.62 | 0.34 |
| Never flag | 0.25 | — | 1.00 | 0.00 | 0.00 | 0.00 |

Mean intact noul on clean gold is 0.34; on omit/typo it is 0.29. Sparse
languages left 0/4 real verses alone. Hausa left 3/4. Always-flag scores
0.75; Jev is 0.02 above that.

Promising required fitness ≥ 0.80, clean accuracy ≥ 0.90, and a Jev
interval entirely above L0003. Clean accuracy is 0.22. Rejected.

The `wrong_language` diagnostic Noul, not the primary, is the usable
signal: it flagged 0/32 clean verses and 27/32 same-script swaps
(FPR 0.00, TPR 0.84). `missing_content` fired on 81% of real gold.
`typo` was 19% FPR / 56% TPR.

**Decision:** do not ship intact-Noul as an auto-flag. A later
confirmation may test only the wrong-language Noul. Keep omit and typo
with L0003 or a specialist. Keep this slice frozen.
