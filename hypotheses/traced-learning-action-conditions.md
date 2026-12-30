# Can a learner restrict a prediction without ruling out a past use?

## Before adding a condition to each action

A search solution can justify a call **somewhere
in a program** for the observed request. A
learner might put substantial probability on the
same call in a context where it has never been
useful. Teach a cheap condition for this mistake.
Previous work [grew features from the predictor](traced-learning-from-activations.md)
and [looked for failures of execution](traced-learning-domains.md).
Here the condition is about when to suggest
a computation. It makes no claim about validity.

[Rule ensembles](https://arxiv.org/abs/0811.1679)
combine simple conditions with a linear model.
Borrow the idea of adding a condition for an
unexplained part of the data, and keeping its
inputs fixed, from [cascade correlation](https://proceedings.neurips.cc/paper/1989/hash/69adc1e107f7f7d035d7baf04342e1ca-Abstract.html).
Try the following constraint on the update.

* Start from the 100k verified searches, retained
  library and PCG logits of the [earlier comparison](traced-learning-from-plausibility.md).
  For each action find the smallest and largest
  values of every request feature on all its uses.
  A feature strictly outside this range defines a
  possible exclusion, one per side. The learner
  may apply just one exclusion per action. Leave
  actions with no evidence unchanged.
* With m actions in a solution and predicted
  probability p, sum m p over the examples covered
  by the exclusion. Choose the largest sum for
  each action. On a match, halve its unnormalized
  probability. Renormalize the whole distribution.
  Check that no occurrence observed during fitting
  takes this penalty. A condition can still exclude
  future uses, especially for rare actions.
* Compare quartering, multiplying by 1/√2,
  choosing by the number of covered requests
  and choosing a random exclusion with positive
  expected mass. Also give each action the same
  average multiplicative discount across requests,
  weighted by its predicted mass in training.
  As a stricter test halve only where the
  covered mass exceeds log twice the feature
  width. Interpret this threshold as a heuristic
  since the probabilities and selection use the
  same observations.
* Score fresh source groups in the training
  exclusions using the fixed search solutions
  rewritten in each training vocabulary. Compare
  predicted mass at the excluded calls to observed
  use, by training frequency as well. Measure
  change in action log loss and rounded price,
  with paired intervals resampling generating
  sources. Predict at least 0.50% lower loss and
  at least twice as much forecast as observed
  mass under the primary rule. Take a rule to
  live search on tune if it reduces loss by 0.50%
  overall and on 4+, beats the random and
  unconditional discounts and does not raise
  average price. Prefer halving, then the stricter
  rule, then the smaller penalty. Require live
  improvement with all costs before dev.
  No dev or locked test. Seed 894203,
  prefix `d28jg`. 2026-12-29 Pacific.
