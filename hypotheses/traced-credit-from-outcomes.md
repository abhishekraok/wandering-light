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

## Before checking the suggested step against actual repairs

A low probability for a program might be easy
to learn from its length. Localizing an error
requires distinguishing steps **in the same
program**. Check where the solver changed a
computation after seeing a counterexample.
These are [existing repairs](traced-learning-edits.md#repeated-edits-in-the-current-solver),
not new alternatives chosen by our verifier.

* Freeze the earlier product models on the 100k
  practice exclusions. For each mining request
  use the model that never saw that source.
  On the earlier corrected teacher's training
  history, compare the first rejected program
  to the corrected one, and separately use
  the last rejection. When these were obtained
  after adding examples, use only the original
  displayed examples to form **all** predictions.
  Reproduce both programs on those examples.
  No prediction from the additional check or the
  corrected solution. No dev, tune or test.
* Before scoring a location, measure what share
  of repairs leave both changed and unchanged
  operations. If none, report this lack of
  evidence. Align the two expression trees from
  the root. Keep copies numbered for alignment.
  Descend through equal actions and mark the
  first differing action on each branch as a
  possible edit site. Compare those roots with
  retained actions in the aligned context. Leave
  deeper descendants of a changed operation
  out of this particular comparison. The change
  is only evidence of a possible repair. There
  can be many equally good locations.
* Within each rejected expression, compare
  the inferred risk of a changed step to that
  of a retained one, with uniform weight per
  repair and ties worth half. Compare to using
  only names and roles, only anonymous step
  evidence with roles, shuffled outcome labels,
  favoring leaves and favoring the final
  operation. Check both directions of execution
  order too. Report how often
  the top-ranked step is a change. Compare
  the rejected root to its replacement and
  the rejected program to the correct one
  separately. Keep observations paired within
  a source for 95% intervals.
* Predict at least 60% step preference for the
  first rejection, with positive lower bounds
  against withholding the values and shuffling.
  Require a gain over position controls, and
  the same direction on last rejections, to
  try spending a limited repair budget this way.
  Treat the comparison as conditional on having
  a repair. It cannot show how often to change
  a program, or that the marked operation was
  the underlying mistake. Prefix `d28br`.
  2026-12-29 Pacific.
