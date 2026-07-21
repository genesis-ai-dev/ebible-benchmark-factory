# MetricX-QE Gata' selection diagnostic

Input run: `20260721T194051Z-luna-gata-differential-lexicon-35685941`

MetricX-QE scored the English source and each candidate without seeing the
Gata' reference. Selecting the lower predicted-error member of each stored pair
produced:

| Measure | Result |
|---|---:|
| MetricX-selected mean forward chrF++ | 35.79 |
| Expected mean from a random pair member | 35.36 |
| Selection gain | +0.43 |
| Higher-chrF candidate selected | 5 / 10 |
| Oracle mean forward chrF++ | 37.72 |
| Oracle matches | 5 / 10 |
| Spearman correlation, negative QE error vs chrF | -0.20 |

MetricX correctly rejected the `MRK 5:2` candidate that changed unclean spirit
to Holy Spirit, but it did not rank the remaining Gata' outputs consistently.
Because the input pairs came from different prompts, this is only a selector
diagnostic, not an estimand about either prompt arm. It is nevertheless enough
to reject a larger paid MetricX selection experiment at this point: only half
the decisions were correct by the stored reference and the mean benefit was
small relative to the available oracle gap.

The exact MetricX evidence is stored alongside its parent run with SHA-256
`00230d4864ecd48ac9e543ad1cc6d008e79a76f399fbc26f6abe293d736f9f1c`.
The parent trials SHA-256 is
`9ad7ef750cda9e38414690bda7779179bb7562551718717f9a95134a71c6d581`.
