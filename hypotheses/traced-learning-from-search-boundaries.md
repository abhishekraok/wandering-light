# Which competing computations determine the cost of discovery?

## Before measuring a change in search cost

Consider a solver that tries programs in order
of total price. A slight price change may move a
program from just before the answer to just after
it. Much cheaper programs still have to run.
Which operations should become more expensive
if we want to make a discovery sooner?

* [Counting all expression trees](traced-pricing-search-volume.md)
  ignores which values actually survive pruning.
  [Counting the final calls](traced-learning-from-attempts.md)
  ignores the price paid to compute the operands.
  [Ranking against samples](traced-learning-progress.md)
  spent the gradient on many proposals well
  ahead of the solution. Instead, trace **each
  attempt back through its arguments**, including
  repeated uses. Add a unit of credit to each
  operand of each attempted call, then propagate
  their totals in reverse order over the stored
  expressions. Each recorded expression needs to
  distribute its total only once. Check this
  against reconstructing every proposed tree.
* Suppose the number of proposals before price C
  is smooth on a small price interval. For a
  price change d, the answer moves by its sum of
  d over operations. The proposals near the
  boundary move on average by their own sum.
  The difference times the local slope of log
  proposals with respect to C approximates the
  change in log work. This is a heuristic with
  rounded prices, ties, changed intermediate
  states and possible changes of answer.
* Use the [archived forward solver](traced-choosing-arguments.md#easier-questions-help-more-after-a-short-search-misses)
  on excluded training sources with its 20k
  learner. Require a shown fit after at least
  100 attempts at a limit of 50k. That covers
  45.98% of requests before changing prices.
  No hidden grades. Reproduce baseline decisions
  and attempts with the recorder enabled.
  Forecast which of two equal and opposite price
  changes finds a fit sooner. For each action
  inside the allowed range, independently add or
  subtract one, keeping reads and prices at 3
  or 24 fixed. Use paired signs with seeds 0,
  1, 2, 3. Primary leaves every action in the
  known program unchanged, so predicting just its
  own cost cannot help. Also vary all eligible
  prices. Permit 200k for each new search and
  treat an unfinished search as censored there.
* Compare the average over the final three
  price levels, the last level, the full prefix,
  and the root operation alone. Do not include
  unvisited ties. Also predict using the earlier
  untyped volume model, the action probabilities,
  the price change of the answer alone and a
  constant. For probabilities use the expected
  change per unit price times the answer price.
  For signed choices any positive slope suffices.
  Report direction accuracy with half credit on
  forecast ties, ignoring equal actual work and
  reporting their share. Pair by source. Also
  check the subset retaining exactly the original
  program under both changes.
* Expect the three-level average to exceed 60%
  accuracy and beat the untyped volume estimate
  and root counts by at least two points under
  protected answers. Require a positive paired
  95% lower bound over each to advance it. Advance
  the full prefix or last level instead if it
  meets the same requirements, preferring the
  full prefix. If a rule passes, test whether
  using it to update a policy actually buys
  solutions. Charge every search and the recording
  and fitting costs before claiming a gain.
  No dev or locked test. Prefix `d28qt` under
  `checkpoints/learning-value-20261221/` in
  the main checkout. 2026-12-30 Pacific.
