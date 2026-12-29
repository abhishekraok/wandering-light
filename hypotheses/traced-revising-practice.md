# Can a learner get better practice by rejecting a wrong answer in place?

## Before continuing forward search through a rejected solution

A learner has an advantage over its deployed solver.
It can find out that its answer was wrong. The usual
one-pass practice discards it. [Early joins](traced-feedback-and-discovery.md#counterexamples-improve-retries-without-improving-transfer)
tried another search after a speculative answer, mostly
with a new example. [Alternative final answers](traced-behavioural-evidence.md)
were hard to select without feedback later. Can we
afford to make the decision **during practice**, while
the search that produced the candidate is still live?

* Use ordinary untrained 100k practice on mining training
  requests. Preserve every displayed example, value
  equivalence and price. At a proposed forward answer,
  including a direct input read, ask the [selective
  verifier](traced-selective-verification.md) whether to
  stop. Accept a verified candidate immediately. Otherwise
  retain the in-progress search, including the chart and
  cache. Other proposals can still hit the goal even though
  its first representative stays in the chart. Rejected
  proposals count. Do not open a new join phase after a
  rejection. Leave the terminal join unchanged when
  forward search finds nothing. Never exceed the original
  limit. No use of verification feedback to construct
  features or to solve evaluation questions.
* Allow up to 4,096 more proposals after a rejection or
  32 shown fits including the first, matching the
  [alternative answer screen](traced-behavioural-evidence.md#upper-bound).
  Also try 512 extra and 8 fits, or 32k extra and 32
  fits. If none verifies, retain a failed example for
  accounting only. Reproduce the reference before each
  continuation. Independently replay the submitted
  programs, first answers and reported corrections.
  Include the cost of all checks, even undelivered ones.
* Refit using just verified solutions with 96 inventions,
  PCG, and the original visible questions. Compare
  practice coverage, attempts, CPU and elapsed, and
  solve rate at 10k and 100k on training tune. Include
  ordinary verification with no continuation and a
  run with the new code stopping after its first answer.
  Expect most useful repairs early because later
  equivalent answers often fail on the same example.
  Test how often a previous counterexample already
  refutes the next candidate.
* Pursue further cost reduction if practice improves
  by a point and at least half the rejections could be
  checked on one known mistake. For a transfer study
  require at least half a point mean gain across the two
  deployment caps, no 4+ loss on average and at most
  5% extra CPU and elapsed on 100k practice plus fit,
  or a point mean gain within 10% extra on both clocks.
  Compare the cheaper policy at extended budgets if
  it survives. No dev or locked test. Main checkout
  `checkpoints/learning-value-20261221/`, prefix
  `d28dv`. 2026-12-29 Pacific.
