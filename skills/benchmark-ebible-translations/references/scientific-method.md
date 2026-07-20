# Scientific method for translation benchmarks

## Contents

1. Decision-first framing
2. Experimental design
3. Sampling and contamination
4. Inference
5. Execution integrity
6. Evidence hierarchy

## 1. Decision-first framing

Write these before code:

- **Question:** the factual uncertainty.
- **Decision:** the prompt, model, retrieval, or workflow choice the result changes.
- **Experimental unit:** normally one held-out source verse or passage window.
- **Treatment:** the smallest exact change that represents the idea.
- **Estimand:** normally paired mean metric difference, treatment minus baseline.
- **Practical rule:** superiority threshold, non-inferiority margin, or equivalence band.

Do not optimize a proxy without testing downstream translation. Retrieval
coverage, BM25, compliance, and token count are diagnostics unless the user is
explicitly choosing on those outcomes.

## 2. Experimental design

Prefer paired randomized designs. Give every arm the same target units and
shuffle calls across arms to distribute provider drift and transient model
behavior. Repeat an identical arm when ordinary API noise is itself material.

Use a factorial design when two interventions may interact. Use a stateful
simulation when the question concerns project accumulation over time; a static
prompt snapshot cannot answer a path-dependent question.

When premium models impose a hard call budget, distinguish a screening design
from a confirmation design. Preserve paired model calls on identical source
units, spend language breadth before adding many verses to one language, and
use a small matched anchor subset for a secondary prompt curve instead of
crossing every unit with every setting. Randomizing a prompt setting across
unrelated verses is unbiased, but matched anchors are usually more precise when
ordinary verse difficulty is large. Preregister the asymmetric allocation and
do not describe a 100–150-call screen as a precise universal ranking.

Change one conceptual variable per A/B arm. Preserve prompt labels and ordering
when labels or order are not the treatment.

## 3. Sampling and contamination

Partition data before calls:

- approved examples available to retrieval or prompt construction;
- development targets used to invent or select a strategy;
- disjoint confirmation targets used once after freezing the strategy.

Exclude evaluation references from retrieval pools, draft generation inputs,
glossary learning, transforms, and prompt construction. Hash corpus files and
record exact indices. Use non-overlapping same-chapter windows for passage
context so local histories do not cross chapters or become other target rows.

Corpus line count is not a training-resource measure. When claiming a language
is low-resource, use external linguistic evidence and confirm that the tested
model's natural baseline is actually weak.

Match the claim's breadth before spending for depth. A result from one language
pair can inform only that pair; it cannot establish what works for low-resource
translation in general. For a cross-language claim, preregister a diverse panel
using outcome-independent resource, family, region, and script criteria, and
treat language—not verse—as the top-level sampling and inference unit. Repeat a
single language only when the production decision is explicitly pair-specific.

## 4. Inference

Choose one primary metric. For surface-form translation in this project, use
sentence chrF++ as the default and BLEU, TER, editing effort, and corpus metrics
as secondary checks.

Report:

- arm means;
- paired effect and 95% interval;
- paired standard deviation and observed minimum detectable effect;
- practical-equivalence probability or a formal non-inferiority result when
  predeclared;
- multiplicity adjustment when comparing several treatments to one baseline.

Absence of statistical separation is not equivalence. Wide intervals mean the
benchmark is unresolved. A large precisely negative interval is evidence
against the technique, even if one secondary metric moves favorably.

## 5. Execution integrity

Run offline validation, then a five-unit smoke run, then the full run. Keep
smoke data separate. Checkpoint after each completed call. Record exhausted
failures and score them as empty in the primary intent-to-treat analysis.

Track requested and actual model, provider, retries, parsing repairs, token
limits, and prompt hashes. Add same-provider, no-repair, and non-truncated
sensitivities when routing or format behavior could explain the result; label
conditioned analyses as diagnostic.

## 6. Evidence hierarchy

Use this order when making a recommendation:

1. disjoint predeclared confirmation;
2. frozen replication on a new language or model;
3. paired development experiment;
4. post-hoc sensitivity or subgroup;
5. offline retrieval or coverage proxy;
6. anecdotes and individual examples.

Record what was ruled out as well as what remains open. Preserve enough detail
that a future agent can reconstruct the estimand without rereading chat history.
