# Can an earlier search predict what another lesson will change?

## Before predicting differences between policies on the same problem

A learner could use an earlier solution to evaluate
a change in its search strategy. Replaying every
search would be expensive. [A size bound](traced-pricing-search-volume.md)
has been tried as a training objective. First
check the premise directly. Given a working answer,
can we tell **which of two other students will find
a solution sooner**? This differs from [similar
gradient updates](traced-helpful-gradients.md).
Check the actual search outcomes.

* Use the [recorded searches](traced-sampling-deep-practice.md#the-policy-improves-slightly-and-longer-solves-slip)
  of students trained with different random
  continuations. They have the same library and
  budget. For each problem, take a verified
  reference solution from the early-only student
  when possible. Otherwise take the student
  trained on all lessons if it solved. The
  random students never supply the reference.
  Verify the saved prices against each forward
  solution. No fitting to the evaluated students.
* Compare every pair on each problem. Count
  which solved when one did, and which finished
  in fewer attempts when both solved and attempts
  differed. Report these separately for the
  forward reference and for a reference ending
  in a backward join. Include the case where
  both returned the reference path. For solve
  changes distinguish a wrong submission from
  not reaching an answer. Report coverage of
  these contrasts including missing references.
  Prediction ties count as 50%. Resample
  generating programs holding all pairs together.
* Prefer lower negative log probability of the
  reference actions. Compare using actual rounded,
  clipped prices. Also use the earlier bound on
  the number of cheaper syntax trees at the
  reference path price. Include each input
  copy at price three and count all action
  arities. For a local control, compare each
  action only to those with the same argument
  types using log probabilities normalized
  within those sets. Compare with a predictor
  using only how rapidly the syntax tree count
  grows, ignoring the reference path.
* Expect the rounded price to predict at least
  70% of effort comparisons for forward
  references. Check whether it can also identify
  60% of solve changes. If effort is predictable
  but the untyped bound does not reliably reach
  80% on forward references, try estimating
  competition from the actual search chart.
  No policy at deployment has the answer. This
  is a test of signals for teaching. No tune,
  dev or locked test. Prefix `d28ja` under
  `checkpoints/learning-value-20261221/` in the
  main checkout. 2026-12-29 Pacific.
