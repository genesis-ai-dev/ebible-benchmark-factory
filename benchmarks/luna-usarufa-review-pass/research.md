# Research contract: source-grounded review pass

## Mission

Test a workflow intervention beyond adding more few-shot examples: a second
Luna call reviews a frozen first-pass translation against the source and either
a generic accuracy checklist or an explicit source-only semantic scaffold.

## Frozen arms

1. `baseline_rerun`: exact original 20-example prompt, called again to measure
   contemporaneous generation variance.
2. `blind_review`: exact prompt plus its frozen first-pass draft and a generic
   clause-by-clause accuracy review instruction.
3. `structured_review`: the same review plus the already frozen English
   semantic scaffold.

All calls use exact `openai/gpt-5.6-luna`, reasoning disabled, with temperature
omitted. Calls are randomized and parallelized.

## Interpretation

The primary runner comparison uses the contemporaneous baseline rerun. We also
compare each reviewed output with the exact frozen draft it was asked to edit;
this secondary comparison is essential for distinguishing an actual repair
from unrelated rerun variation. Manual inspection checks the five known
failure classes.

A review workflow is promising if it improves mean chrF by at least two points
over the contemporaneous baseline without new major semantic errors, or
repairs at least two known major errors without degrading other items.

This is iterative development on five reused verses. Any winning mechanism
requires a fresh multilingual confirmation set.
