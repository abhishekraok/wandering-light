# Would a possible next observation change the search policy?

## Before estimating how much the learner could change

Suppose a particular instruction appears in
the answer to the current question. How much
could it then raise its own probability?
An initially unlikely instruction might be
easy to reconcile with the previous lessons
or it might contradict them. This is an
approximation inspired by [predictive
normalized maximum likelihood using influence
functions](https://arxiv.org/abs/2011.10334).
An earlier [unfamiliarity test](traced-uncertain-predictions.md)
shrunk every logit on a question together.
Here the possible improvement varies by action.

* Keep the practice, solutions, vocabulary,
  fitted coefficients, early stopping rule
  and budgets of the [shared policy](traced-roles-across-examples.md#changing-shared-training-explains-the-single-input-loss).
  Standardize as before. Rotate into the
  feature basis of the [price fit](../experiments/price_fit.py).
  For feature j and action a, take the diagonal
  curvature of the regularized likelihood
  at the fitted weights. This is 16 plus
  the sum over lessons of mass times
  xⱼ² pₐ(1−pₐ). No evaluation examples enter
  this calculation.
* For a new standardized and rotated question
  x, hₐ is the sum of xⱼ² over those respective
  curvatures. For each possible action y,
  take one step on the hypothetical observation
  y using the inverse diagonal curvature.
  Score y by its own softmax probability
  after changing logit a by
  η hₐ (1[a=y] − pₐ). Normalize all these
  self scores and charge the usual clipped
  rounded prices. No actual update persists.
  Compute all scores with a single shared
  denominator and one correction per action.
  Verify against independent explicit updates.
* Use η = 1/8 primarily. In the absence of
  data, a standardized row with squared norm
  near 200 would then move a rare logit by
  about 1.56. Check a full observation and
  1/32 for scale. At 1/8 average h over
  actions on each question, or over practice
  questions separately for each action.
  Also match the entropy of the primary
  predictions per question by changing
  the temperature of the original prediction.
  Compare a fixed permutation of h across
  actions. Seed 193273. Check top choices,
  price changes, and actual submissions.
* Average 100k and 200k on excluded training
  sources, pairing by generator. Expect a
  larger gain at the short limit. Require
  at least 0.50 points with positive lower
  95% limits over original and matched
  entropy, better 4+, at most 0.50 points
  more wrong and at most 5% more executions
  to advance to a paid run. This screen
  reuses fits, so cannot establish cost.
  No dev or locked test. Prefix `d28oj`.
  2026-12-30 Pacific.
