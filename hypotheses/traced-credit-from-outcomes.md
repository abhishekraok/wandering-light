# Can final outcomes teach a learner which step to distrust?

## Before localizing a failure from the answer alone

The learner often needs to [overturn a plausible
answer](traced-selecting-a-policy.md#confidence-does-not-resolve-the-disagreements).
Earlier [behavioral tests](traced-behavioural-evidence.md#fitting-a-preference-rule-on-disagreements)
tried to train on the few questions with both good
and bad fits. There are many more ordinary practice
outcomes. A successful computation offers evidence
for each step. Failure suggests that at least one
step went wrong. Can the learner put that evidence
to use without another search or an intervention?

Use a form of [multiple instance learning](https://arxiv.org/abs/1804.01146).
For a candidate path, assign step i a probability
qᵢ = sigmoid(wᵀxᵢ + b) of being compatible with
a good solution. Model the probability of success
as the product of qᵢ. Fit by binary log loss
**only on the final outcome**. The product is a
working approximation and the individual risks
need not identify the actual cause of failure.

* Use the 100k verified practice paths from the
  [public optimizer comparison](traced-fitting-search-prices.md)
  for each corresponding training exclusion. Include
  every visible fit, right or wrong. Learn from the
  first submitted program only. Use `d28aw` for
  the exclusions. For a separate replication train
  on all mining sources in `d28ax0` and evaluate on
  training tune. Keep sources and requests disjoint
  and report any upstream overlap. No dev or
  locked test.
* Score the [audited candidate archive](traced-behavioural-evidence.md#headroom-in-the-same-chart)
  found by a different, corrected teacher at 50k.
  That teacher and our practice both exclude the
  scored group. Use the first eight proposals
  within 4096 further attempts as the primary
  comparison, and 512 for scale. Respect misses.
  Preserve the first on a tie. Check the expanded
  programs and independently reproduce the shown
  targets. Do not pass labels to the worker
  extracting observations.
* Expand learned calls into their original actions.
  For each step, include its operation, whether it
  is final, its arity, and [anonymous relations](../experiments/relational_features.py)
  between operands and result, original inputs
  and result, and result and goal. Include reads,
  merging their names, and an indicator for
  missing operands. No numbers, references,
  search order, prices, length labels or fresh
  examples in the learned evidence. Compare the
  product with mean and sum pooling followed by
  one logistic prediction per program. Use the
  same step features, summed losses and a fixed
  quadratic weight penalty with coefficient 16,
  leaving the intercept free.
* Ablate the operation identities or the visible
  relations. Try just length, shuffle training
  outcomes (seed zero) and compare with simply
  picking the first or the cheapest complete fit.
  Check the probability that a correct program
  beats an incorrect one on the **same** request,
  giving ties half credit, before checking solves
  and wrong answers. Keep 4+ and source-paired
  95% intervals. Distinguish a useful verifier
  from being able to identify a faulty step.
* Expect at least 60% preference accuracy and
  0.50 points over keeping the first answer on
  excluded sources, positive on 4+ with the same
  sign on tune. Require at least 0.25 points over
  the better pooled predictor and positive paired
  lower bounds against omitting the relations
  and shuffling to credit the step evidence. A
  simpler method reaching the solve target can
  also advance as a baseline. A live comparison
  must charge verification, collecting alternatives
  and the cost of training and must include a
  longer first search. No claim on compute from
  this replay. Prefix `d28bq` in
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.
