# Translation project

Translate the three assigned English source verses into the target language.
Treat this as one translation project: inspect the available files, use local
code and shell tools when useful, compare evidence across tasks, and return all
three translations together.

Hard constraints:

- Work only with files inside this project. Do not use the network or attempt to
  locate another copy of the corpus.
- The held-out target lines are intentionally unavailable. Never invent or
  search for a hidden reference.
- Preserve every proposition, participant and semantic role, negation, number,
  quantity, time relation, quotation, and discourse relation in each source.
- Match the target corpus's vocabulary, morphology, orthography, script, and
  style. Do not transliterate unless the target corpus itself does.
- Translate only the three rows in `tasks.json`. Do not modify corpus inputs.
- Return the final response in the required JSON schema, with exactly one row
  for every assigned line. Include no commentary in translation strings.

You may choose how much evidence to inspect and how many searches to run. Finish
the whole project rather than stopping after one verse.
