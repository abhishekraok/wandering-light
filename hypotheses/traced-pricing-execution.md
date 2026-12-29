# Can a learner price the work of executing an operation?

## Before changing the odds of expensive actions

The [temporary guide](traced-feedback-and-discovery.md#the-temporary-guide-favors-paths-that-it-already-likes)
spent 60.64% more CPU per attempt on later requests.
An action that appears in many solutions may still be
too costly to try indiscriminately. The [earlier
correction](traced-learning-from-attempts.md) counted
attempts relative to uses. Here estimate work per
attempt, including calls made to complete a delayed
calculation. Adjust the next policy once, before
serving new requests.

This borrows the distinction between evaluations
and their costs from [cost-aware optimization](https://arxiv.org/abs/2003.10870).
Here the score is the probability of an action in a
verified solution. The solver's search over compositions
means dividing that score by a cost is only a heuristic.

* Profile the `d28z` 100k verified practice on each
  training complement. Require the same programs,
  grades and work counters. Collect applications by
  operation and VM fuel charged on actual execution
  including deferred evaluation and excluding top-level
  cache hits. Use the existing 16 units of work per
  application plus the observed fuel. Smooth the mean
  with 32 applications at the pooled mean. Price
  operations learned after practice at the pooled mean.
  A VM charge is a proxy, so measure real CPU and
  elapsed. No changes to the VM, ordinary cost bound
  or treatment of a solution.
* With the fixed learned dictionary and model, subtract
  half the log of relative cost from each logit. Repeat
  with the opposite sign. Compare to zero correction,
  shuffling the correction within argument signatures
  and assigning the same costs in order of increasing
  expanded program length within signature. Hold the
  distribution of corrections fixed in those last
  controls. Check actual changes in integer prices and
  ordering. Use one training history per fold as in
  the fit. At deployment never observe grades, work
  measurements or other requests.
* First screen at 200k on excluded sources, warm
  builds, end-only deployment, 10% backward steps and
  the usual scheduler. Rotate the arms. Regrade
  independently. Verify ordinary model parity. Assess
  4+ and overall solve and wrong rates paired by
  generating program. For this diagnostic compare
  deployment cost. Predict 10% less CPU with at most
  0.25 points lost in solves, 0.50 on 4+, and greater
  savings than the length rule.
* Proceed for at least 8% savings of both deployment
  clocks within those loss limits, or 0.50 points
  gained overall, no loss at 4+ and at most 3% higher
  CPU and elapsed. Allow a simpler passing length
  rule as a secondary result. Only then measure costs
  including training and learning the correction,
  repeat across orders and reinvest as in the
  [live comparison](traced-pricing-answers.md#before-reinvesting-the-savings-from-predicting-mistakes).
  For transfer require either a positive paired 95%
  lower bound with improvement at 4+ at covered cost,
  or 5% whole-job savings on both clocks with lower
  bounds above −0.50 overall and −1.00 on 4+. Keep
  comparing to the length and shuffled controls.
  No tune, dev or test. Evidence prefix `d28aj` in
  `checkpoints/learning-value-20261221/`. 2026-12-29 Pacific.

## Paying attention to execution saves time and loses longer solutions

![Execution work and results on longer programs](../reports/learning-value-20261221/pricing-execution.png)

Charging for measured effort saved **15.40% CPU**
and **14.95% elapsed** in a single deployment sweep.
It missed the limit on losses at 4+. Reassigning the
same measurements in order of program length saved
as much time and lost less at 4+. That rule still
uses the measured cost distribution by signature.

| Cost assigned to the action | Solved | 4+ | Wrong | CPU change | Elapsed change |
|---|---:|---:|---:|---:|---:|
| None | 76.42% | 62.92% | 18.07% | Reference | Reference |
| Measured | 76.38% | 61.80% | 17.83% | −15.40% | −14.95% |
| Reordered by length | 76.33% | 62.22% | 17.97% | −15.69% | −15.15% |
| Shuffled within signature | 76.23% | 61.94% | 18.02% | +4.81% | +3.90% |
| Opposite sign | 75.50% | 61.38% | 18.46% | +29.60% | +28.16% |

The measured correction changed 77.19% of integer
prices and the set of ten cheapest actions on 94.74%
of requests. It made 3.39% more attempts and 8.52%
more uncached calls while reducing solver CPU by
18.68%. Some actions applying a function to a list
cost over 14 times the mean per proposal in every
fold. The measured rule lost 0.05 points [−0.77,
0.64] overall and 1.12 [−2.49, 0.14] at 4+. Ordering
by length lost 0.70 [−2.10, 0.68] at 4+. Neither
qualifies for a full cost sweep.

Practice decisions and counts agreed, ordinary
deployment reproduced its earlier answers and work
and independent regrading passed. These are warm
deployments at the fixed 200k search limit and
exclude the cost of learning. See `d28aj-results.json`,
`d28aj.log`, `launch/d28ajentry.py`,
`launch/d28ajentry.sh`, `launch/d28ajnative.py`
and `launch/d28ajgrid.py`. 2026-12-29 Pacific.

## Before predicting how the price of an action changes with the request

An operation that loops over an argument can be
expensive on one problem and cheap on another.
A fixed surcharge might discourage the very action
needed on the cheap problem. Can we predict *relative*
execution costs before searching, using the request
description the policy already computes?

* Reuse the instrumented 100k practice traces above.
  Recover one observation per request, checking all
  repeated observations. On each training complement
  fit the cost table exactly as before. On top of it
  regress the log ratio of observed cost per application
  to this table separately for each action. Use the
  same input and output features as the policy, centered
  and scaled on the complement only. Weight by attempts
  normalized to one per operation, use a ridge penalty
  of 0.1 on mean squared error and clip predicted cost
  multipliers to [0.25, 4]. No correction for unobserved
  actions. Compare a regression on log mean and maximum
  displayed pair length, the length-ordered cost table,
  a constant price for all actions and shuffling the
  full conditional corrections between requests.
* On excluded sources predict the distribution of
  execution work *within each request*. Multiply
  estimates by the actual attempts at scoring only.
  Normalize predicted and actual work to shares.
  Use half the sum of absolute differences, weighted
  by total work across requests. Record any charge
  outside observed applications. This tests the
  distribution of work given the mix of actions.
  It cannot predict how many attempts the solver
  will make or how it will change its mind.
* Expect a relative error reduction of 10% over
  the measured table. For a deployment trial require
  that reduction in aggregate and an improvement in
  each fold over the table and shuffled requests.
  Include the simpler regression if it passes.
  For a survivor separate the effect of the varying
  component by also changing prices relative to each
  operation's own average. Keep the original screen
  on 4+ and cost, measuring fresh deployments before
  any timing extension. Same training sources, no
  tune, dev or test. Evidence prefix `d28ap`.
  2026-12-29 Pacific.
