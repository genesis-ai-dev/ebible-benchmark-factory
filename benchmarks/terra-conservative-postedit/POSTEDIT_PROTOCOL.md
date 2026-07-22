# Conservative post-edit protocol

For every assigned verse:

1. Treat the supplied baseline draft as presumptively correct. Do not seek
   novelty or stylistic variety.
2. Decompose the English source into propositions, participants and semantic
   roles, negation, number, quantity, time relations, quotation structure, and
   discourse relations. Check each item against the draft.
3. Run the required top-ten retrieval command, inspect immediate passage
   context, and search target-language concordances only to investigate a
   concrete uncertainty or possible defect.
4. Prefer exact target-corpus constructions from close semantic and syntactic
   parallels. Do not substitute a synonym merely because it is also possible.
5. Decide `keep` if no evidence-supported defect exists. Decide `revise` only
   for a concrete semantic, grammatical, orthographic, or corpus-consistency
   defect supported by cited corpus line numbers.
6. Write `.runner/postedit_evidence.json` before translating, using:

```json
{
  "tasks": [
    {
      "line_number": 123,
      "decision": "keep",
      "defects": [],
      "supporting_lines": [120, 124],
      "semantic_check": "Brief source-to-draft completeness check."
    }
  ]
}
```

For `revise`, `defects` and `supporting_lines` must both be nonempty. For
`keep`, `defects` must be empty. The final translation must reproduce a kept
draft byte-for-byte. Every revision must be limited to the recorded defects.
