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

## Tracing competing programs predicts the cheaper search

![Choosing the cheaper price change by following competing calls](../reports/learning-value-20261221/credit-for-competing-computations.png)

**Count the work inside the operands.** With
every price in the original answer held fixed,
the whole history predicted the cheaper direction
86.17% of the time. That beats the untyped volume
estimate by 5.05 points [3.86, 6.25] and counting
only final operations by 8.41 [7.20, 9.62].
The predicted direction was accurate in 85.43%
to 86.68% across perturbation seeds.

| Estimate | Fixed answer price | Same fit | All eligible prices | Same fit |
|---|---:|---:|---:|---:|
| Change in answer price alone | 50.00% | 50.00% | 83.12% | 83.16% |
| Action probabilities | 79.74% | 84.71% | 90.69% | 93.81% |
| Untyped tree count | 81.12% | 86.09% | 91.20% | 94.39% |
| Last operation, full history | 77.76% | 82.15% | 90.49% | 93.12% |
| Entire programs, last price | 78.16% | 81.81% | 89.22% | 91.29% |
| Entire programs, last three prices | 85.26% | 90.65% | 93.18% | 96.11% |
| Entire programs, full history | **86.17%** | **91.60%** | **93.56%** | **96.45%** |

* The registered three-level forecast also passed,
  gaining 4.14 points [2.84, 5.45] over volume.
  The full history was simpler and slightly more
  accurate. The last price alone contained 17.03%
  of attempts on average. The last three contained
  60.65%. There is no evidence here that giving
  extra weight to the boundary helps.
* Same fit keeps the cases where both perturbed
  searches return exactly the original program,
  78.76% and 73.25% respectively. Equal effort
  excluded 0.13% in each condition. Neither side
  ran out of attempts with answer prices fixed.
  With all eligible prices changed, 0.03% of
  pairs had an unfinished search, charged the
  full allowance. The prediction used the direction
  of the change. Its magnitude need not be accurate.
* Replayed every baseline decision and checked
  reverse accumulation against an explicit recursive
  count on every attempted tree, including invalid
  executions. Coefficients times prices recovered
  the exact sum of proposal charges. This experiment
  measures direction given an earlier successful
  search. No solve, timing or hidden-grade claim.
* Registered in `ef423d0f`. See `d28qt-frozen.json`,
  `d28qt-interventions.json`, `d28qt-results.json`,
  `launch/d28qtprobe.py`, `launch/d28qtgrid.py`,
  `launch/d28qtapply.py`, `launch/d28qtscore.py`
  and `launch/plot-credit-for-competing-computations.py`.
  2026-12-30 Pacific.

## Before learning from the competitors alone

Let **a** count actions in the solution, **b**
their average counts per competing program and
**p** the action probabilities before rounding.
Leave the fixed-price reads out of all three.
For logits giving prices −2 log p, a direction
that reduces the forecast cost, up to scale, is

    a − sum(a) p − (b − sum(b) p).

The first terms are the usual supervised update.
The remaining correction does **not require the
answer**. When an operation is used more in
competing programs than the probabilities suggest,
it should be more expensive. The correction could
still hurt. A successful operation may help so
often precisely because it is tried a lot.

* Freeze the same verified 20k learner separately
  for each training complement. Run it forward for
  up to 4096 attempts per earlier practice request.
  Stop on the first visible fit. Count cumulative
  competitors including the final call, whether
  the search ends with a program or without one.
  Use no new grades. Use the full history from the
  preceding experiment. Check counts and decisions
  against ordinary execution and recursive totals.
* Apply one step to the existing logit fit. Use its
  standardized inputs with an intercept, charging
  the same ridge cost of 16. Use the existing
  [preconditioner](../experiments/price_fit.py)
  with the original prior and competitor masses.
  Ignore rounding and clipping for this step.
  Normalize by the root mean squared price change
  under the old probabilities on practice, centering
  each change by the old probability mean. Primary
  step has scale 0.5 in price units. Also try
  0.25, 1 and reversing the primary direction.
* At 0.5 compare using only the final operation of
  each attempt, shuffling corrections between
  requests, a global intercept alone, and increasing
  confidence in the incumbent logits. All see the
  same learner and priced vocabulary. Check how
  often prices actually move and separate the
  effects on earlier work and on new requests.
* Freeze submissions at 10k and 50k on excluded
  sources under forward search. Reproduce the
  ordinary decisions before interpreting any
  change. Regrade and pair by generating source.
  I expect faster discovery on shared successes.
  Try the full solver at a scale gaining at least
  0.50 points overall and improving 4+ at one
  budget with no more than 0.25 points lost at
  the other, or saving 10% of attempts on shared
  successes with no solve loss at either. Include
  simpler qualifying controls and check whether
  full credit helps over them. Charge training
  and both clocks before any cost claim. No
  dev or test. Prefix `d28qu`. 2026-12-30 Pacific.
