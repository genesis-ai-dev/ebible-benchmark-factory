# Mandatory revision protocol

Every supplied draft is guaranteed to contain at least one improvable defect.
For every assigned verse:

1. Preserve all correct material, but identify at least one concrete semantic,
   grammatical, orthographic, or corpus-consistency weakness.
2. Check every English proposition, participant and role, negation, number,
   quantity, time relation, quotation boundary, and discourse relation.
3. Run the required top-ten retrieval, inspect passage context, and use
   target-language concordances to test the weakest span.
4. Prefer the smallest source- and corpus-supported improvement. Do not make an
   arbitrary synonym substitution merely to satisfy the change requirement.
5. Write `.runner/postedit_evidence.json` with `decision: "revise"`, at least
   one specific defect, at least one supporting corpus line, and a semantic
   check for every task.
6. Every final translation must differ from its baseline draft and must limit
   its changes to the recorded repairs.

Schema:

```json
{
  "tasks": [
    {
      "line_number": 123,
      "decision": "revise",
      "defects": ["Specific weakness and intended repair."],
      "supporting_lines": [120, 124],
      "semantic_check": "Brief source-to-draft completeness check."
    }
  ]
}
```
