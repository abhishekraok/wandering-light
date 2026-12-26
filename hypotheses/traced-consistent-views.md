# Can a learner use a question even when it finds no answer?

## Before measuring stability under resampling, 2026-12-25 Pacific

The [online learner](traced-stream-statistics.md) records an
input covariance, action frequencies and their cross moments.
A request usually shows only a few examples. Which changes to
an action prediction reflect the task, and which depend on the
particular examples? Two parts of the same request give evidence
about noise even if search found no answer. We can use that
evidence without proposing a single additional program.

[Leave-one-out tasks](https://openreview.net/pdf?id=asgBo3FNdg)
and [adaptive regularization](https://arxiv.org/abs/1307.1493)
motivate the trial. Estimate how feature differences within
a task vary across the training stream. Penalize a change
in a predicted action score along these directions. Once
absorbed in the fitted coefficients this adds no solver work
and no dependence on training questions at inference.

* Start with the [ungraded learner](traced-learning-without-requests.md),
  50k mining stream, order 0. Reuse its exact final estimates,
  library, calls and synthetic backward rules. Rebuild the feature
  covariance from the submitted action counts with calls inlined
  as at each update. Verify against the released estimator.
  Never train from a grade, a held-out example, tune or dev.
* Form disjoint random halves of the visible pairs, and
  separately leave out one and compare with the complete
  question. Use a fixed seed. Average the outer product of
  the change in standardized features. Compare using all
  requests, only submissions and only unanswered requests.
  Compare directions with their diagonal, a random relabeling,
  or an equal-trace increase in the isotropic penalty.
  Add this matrix to the normal equations of the original
  predictor with mean diagonal 0.0125, 0.05 or 0.2 alongside
  the original 0.05. Keep priors, shrinkage and price scale.
  Check that the new rule actually reduces sensitivity. A
  stable action can still be wrong.
* Before launching a full comparison, test the original,
  all-questions and equal-trace controls on tune, then compare
  masks or strengths if informative. 10k and 50k, lifted
  vocabulary, lazy, call cache and 10% joins. Expect greater
  accuracy on 4+ steps, where correct programs need several
  choices. A useful result gains a point at one cap, loses
  at most half a point at the other and improves 4+ at the
  winning cap, or saves 10% solver CPU at equal or better
  accuracy. Compare against a uniform increase in shrinkage
  at the same scale before crediting consistency. If promising,
  check orders 1 and 2 and make the update live. Compare
  held-out training groups at the first attempt rung covering
  total CPU and elapsed including training. Increase the
  cheaper budget by 25%, 50%, 100%, then double further
  as needed. Require independent grading and a positive
  source-paired interval before a dev registration.

Private pilot under `checkpoints/learning-value-20261221/`
in the main checkout.
