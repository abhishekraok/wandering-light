# Does a useful intermediate have to be a likely answer?

## Before separating continuing from finishing

A search that has learned to do useful work
often still tries to finish a program with
that same work. A step that makes a good
answer can also be an expensive distraction
if it becomes an input to everything else.
Can search learn this distinction cheaply?

[Earlier work](traced-learning-goal-tests.md)
tried a menu of last steps on misses.
[Delaying by inferred type](traced-learning-completion-costs.md)
saved attempts on shared solutions but cost
execution time. Here price **each step twice**,
once as the end and once for reuse. Pay for its
execution only once. The second price changes
the cost of reaching every later expression.
This borrows the idea of accounting for work
outside a fragment from [Klein and Manning](https://aclanthology.org/N03-1016/).
There is no optimality claim for a capped search
with merging and backward jumps.

* Keep the [one-pass solver](traced-fitting-search-prices.md#the-quicker-fit-gives-the-same-programs-on-traced-dev)
  with selective verification at 100k, 96
  learned functions, PCG, deferred evaluation
  by type, caching and 10% refined backward
  search. In the compressed verified paths,
  count how often each operation is the root,
  ignoring reads. Estimate the chance of ending
  per operation by shrinking toward the pooled
  ending rate with four observations of prior
  weight. Multiply the existing conditional
  probabilities by this chance and renormalize
  for the final operation. For interior steps
  use its complement. Keep the same rounding,
  limits and input-copy cost.
* Schedule a proposal using the sum of its
  children's interior prices plus its ending
  price. Cap that last price by its interior
  price plus the cheapest consumer across
  both price lists minus one. Then even a step
  delayed as unlikely to finish is screened
  before it could serve another step. Accept
  matches when screened. File any other result
  for reuse at the interior price. Use ending
  prices for the last operation of backward
  search as well. Check that setting the two
  prices equal recovers original decisions,
  work and submissions. Check a delayed child,
  a child screened ahead of its reuse price,
  and a binary call.
* Compare using both prices, changing only
  endings, changing only interior costs, and
  shuffling the ending rates among operations
  of the same signature (seed 0). Also estimate
  the two conditional distributions directly
  from the same paths with separate regularized
  fits to terminal and interior action counts.
  The last comparison asks if the role of an
  operation depends on the problem. Match
  features, optimizer and regularization.
* Start on training tune at 10k and 100k.
  Predict fewer attempts to shared correct
  answers and a gain for the two-price learner
  on longer tasks. Advance on at least one
  point with higher 4+ on either budget and
  no more than half a point lost overall on
  the other, or a 10% saving on both search
  clocks with no loss at either limit. Compare
  mistakes and independently grade submissions.
  Compare against shuffling before attributing
  gains to the roles. Fit time excluded here.
  For any survivor, refit on excluded sources
  and cover complete job CPU and elapsed with
  longer control search before considering a
  frozen dev comparison. Require a positive
  paired lower bound by generating program
  and no 4+ loss at covered cost. No locked
  test. Prefix `d28bv` under
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.
