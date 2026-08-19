Generated drafts land here as `aii.jsonl`, `sus.jsonl`, and `gun.jsonl`.
Each row is the gold extract plus a `generations` array, one object per
keep fraction. A generation stores the draft, the visible and redacted
cell indices, and the 10 retrieved example pairs. `jobs.jsonl` is the
resumable checkpoint. This directory stays empty of drafts until
`ebiblebench traces-generate --yes`.
