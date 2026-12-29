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
