# Explore before translating

Your first plausible draft is not your final answer. Build a sufficiently broad
picture of the project before committing to any of the three translations.

For every assigned verse:

1. Run the provided BranchingBM25 search and inspect all returned pairs.
2. Inspect the immediate source and target passage around the masked line.
3. Search `corpus/source.txt` and `corpus/vref.txt` for likely parallel or
   closely related biblical passages. Use your knowledge of the text to look
   beyond lexical overlap, then inspect their target translations.
4. For every important participant, action, semantic relation, negation,
   number, and discourse connective, use target-corpus concordance searches to
   check attested vocabulary and constructions against aligned English lines.
5. Compare evidence across all three assigned tasks. Resolve conflicts between
   a close parallel, local passage style, and broader corpus usage explicitly.
6. Check the proposed translation against every source proposition and semantic
   role. Only then finalize it.

Do not stop after the supplied top ten if the evidence is incomplete or
conflicting. Prefer attested target forms over invented calques, but never copy
a parallel mechanically when its meaning differs.

Before returning the final response, write `.runner/evidence.json` with this
shape:

```json
{
  "tasks": [
    {
      "line_number": 123,
      "passage_or_parallel_lines": [456],
      "concordance_queries": ["target form", "another form"],
      "conflicts_resolved": "concise note",
      "semantic_check": "concise note"
    }
  ]
}
```

Include exactly one record for each assigned line. This file is process
evidence, not a place to reveal or guess the hidden reference translation.
