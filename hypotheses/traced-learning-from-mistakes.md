# What can a wrong answer teach?

## Before attributing discoveries to mistakes, 2026-12-26 Pacific

An apparently successful program may fail on new
examples. Its reusable parts may nevertheless be
valuable. [Correcting the answers](traced-learning-from-corrections.md)
changes future search, so it cannot tell us what the
failed programs themselves contributed. Use the
[fixed practice trajectories](traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems)
on which training never calls any new functions.
Use grades **after practice** to separate the evidence.
This experiment asks where the benefit comes from.
It needs a grader for attribution.

* Start with all three practice orders on the training
  source folds. Use only the same 25k ungraded
  submissions for each complement. Freshly replay
  grades against the training pairs. Use every
  submission, correct or mistaken, to set primitive
  prices. Keep the same training order, update rule,
  capacity, selection criterion and maximum library
  size. Change only which paths can vote for new
  functions and contribute to their price estimates.
  Recompute and verify the original full and no-library
  models.
* Contrast candidates drawn from errors, correct
  submissions, all submissions and none. Compare
  errors to an equal-size random subset of correct
  paths, sampled without replacement by practice
  seed and restored to arrival order. Keep raw vote
  totals, no upweighting. A smaller subset may afford
  fewer functions and make those functions more
  expensive. Measure the share of slots filled and
  use on correct deployment paths.
* Use the same 100k deployment, own discovered rules
  and costs, grading each program independently.
  Pair by generating source with practice orders
  together. Check solve rate, 4+, wrong answers and
  deployment clocks. No new training-efficiency
  claim. Count use of a function learned from errors
  separately from net solve benefit.
* Predict errors alone contribute **at least a quarter**
  of the previously measured gain from inventions.
  Require a positive paired 95% lower bound and higher
  4+ vs no library to say they teach useful code.
  Adding errors to all correct paths is a separate
  test of marginal value. Compare against the matched
  correct subset before crediting errors specifically.
  Only if a split improves on the full library with
  a positive paired lower bound and no 4+ loss, try
  approximating that distinction using visible
  examples alone. No dev or locked test. Prefix `mf`
  under `checkpoints/learning-value-20261221/`.
