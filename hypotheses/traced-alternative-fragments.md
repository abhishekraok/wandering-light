# What solutions did the chart discard by merging programs?

## Before collecting alternatives, 2026-12-21 Pacific

[Looking beyond the first solution](traced-behavioural-evidence.md)
mostly recovers other ways to reach the final goal. Meanwhile
the search merges intermediate computations if their results
on the shown examples are identical. See the discussion of
observational equivalence in [Probe](https://arxiv.org/abs/2010.08663).
This saves work in further expansion, yet two representatives
can disagree on future inputs.

Retain the first few alternative expressions for a column
**without expanding them**. A chosen expression can then be
substituted into the final answer. Each substitution gives
a candidate that may be absent even from a much longer
enumeration. We can learn about the choice of representative
separately from the decision to expand a search node.

* Use the corrected price model and lifts, 10% joins, delayed
  evaluation and cached calls at 50k on tune and held-out
  mining groups. Each mining policy was trained with the
  evaluation groups excluded. Keep up to eight distinct
  replacements per retained fragment in first-seen order
  within a bounded store. Require equal values on every
  shown example. Report a smaller prefix too. Substitute
  at one non-root node of the solution, including input
  copies, with a limit of 64 alternatives. Retained
  syntax may also be shared across positions. Check
  original search path, work and grade parity. Independently
  grade each candidate including the whole program fuel
  check. Missing or ungraded data are incomplete.
* First test an oracle that always chooses a correct
  candidate if present. Predict at least three percentage
  points potential gain on the pooled mining groups,
  at least two at 4+ and positive on tune. The oracle
  observes grades and is only an upper bound. A limited
  store could make it too pessimistic about the effect of
  merging. Therefore also try replacing a single call with
  any same-arity operation or compatible copy at the same
  position, including the root, subject to the same
  VM constraints. Try the latter separately if merging
  falls short. Use at most 4096 such proposals per fit
  and still keep at most 64 distinct candidates.
* If either screen passes, fit a conservative preference
  using only mining examples. Compare candidate cost,
  edit and operator, input dependency, local context and
  the original solution. Include a task-independent
  choice, first fit and the best earlier comparison as
  controls. Actual deployment must include generation,
  choosing and validation in CPU, elapsed and attempt
  limits. Require a point gain at a covered budget
  with positive change at 4+ and a lead over the simple
  control on tune. Include a cheaper control with up to
  twice the attempts in increments of 25%, 50% and
  100% where necessary. Require independent grouped
  confirmation in fresh folds before a dev comparison.
  No locked test or world eval.

Evidence and exploratory code under
`checkpoints/learning-value-20261221/` in the main checkout.
