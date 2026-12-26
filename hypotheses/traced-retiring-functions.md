# Should an unused invention remain callable?

## Before measuring later demand, 2026-12-26 Pacific

[Inventing functions while learning](traced-learning-during-service.md#new-functions-account-for-most-of-the-library-gain)
helps. Creating shortcuts also grows the number of
actions to store, price and consider. The [streaming
learner](streaming-function-discovery.md) chooses functions
by estimated compression, whether the search ever
uses them or not. Test the simplest evidence available
after activation. Did the learner actually call the
function in a later answer?

In the [visible-only practice logs](traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems),
the median library shares 85.42% of definitions with
the menu active in the last practice batch. A median
37.50% of all exported definitions had this opportunity
but no use in a submission in that batch. This checks
only the training condition. A function could be
useful despite no recent demand.

* Reproduce the 25k ungraded practice learner that uses
  calls from the start. Preserve every practice answer
  and earlier update. During each batch keep one flag
  per active call. Mark it on a submitted path, even a
  potential mistake. At **final export only**, omit an
  otherwise selected function if it was callable in the
  last batch but unused. Match by typed pattern, never
  by a recycled name. Keep unseen functions and leave
  removed slots empty. Recompute prices on each menu.
  Measure the share of subsequent calls retained on
  correct answers in the unchanged deployment, without
  feeding that information to the learner.
* Compare the complete learner, this policy, a random
  choice among the same eligible definitions and
  keeping the highest-ranked ones by the existing
  compression score. Both controls must keep exactly
  the same number and identities of new functions,
  and the same number of previous functions. Check
  that the production policy, all earlier decisions
  and the selection rule reproduce independently.
  Count numerical policy bytes, complete file bytes,
  learned definitions and body tokens separately.
  A smaller export does not shrink the training table.
* Use the same excluded training sources and orders.
  Rotate the timing order. Include preparation, discovery,
  learning, selection, export, 100k deployment and
  grading. Give the full learner and size controls
  10%, 25%, 50%, 100% and then doubling more attempts
  if needed for the first covering median CPU and elapsed
  after summing folds. Check 4+, errors and individual
  orders. Use source-paired 95% intervals over orders.
* Expect at least 25% fewer functions, preserving
  at least 90% of later calls. Require a solve lower
  bound above −0.50 points against full at covered
  cost and less than 5% overhead at equal limits.
  Credit the use flag as a better selection rule only
  if its lower bound is positive over both controls.
  To claim a compute win require both clocks to fall
  by at least 10% with the solve bound, or a positive
  solve lower bound and better 4+ over full at covered
  cost. No dev or locked test. Prefix `ret` in
  `checkpoints/learning-value-20261221/`.
