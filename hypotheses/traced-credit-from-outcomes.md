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
These are [existing repairs](traced-learning-edits.md#repeated-edits-in-the-current-solver-2026-12-25-pacific),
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

## Choosing by step probabilities loses solutions

**Keep the first fit.** The product model
preferred a correct program to a wrong one
59.45% of the time within a disagreement. The
order of discovery alone got 63.18%. Choosing
by the product reduced solves by 2.48 points
[−3.46, −1.54] on excluded sources. These are
first choices among the archived fits from a
single search at 50k, within 4096 additional
attempts. No extra compute was charged for the
verifier, the alternative answers or training.

| Rule | Within-request preference | Solve | 4+ | Wrong | Solve on tune |
|---|---:|---:|---:|---:|---:|
| First | 63.18% | 75.69% | 60.96% | 16.46% | 73.88% |
| Lowest price | 62.60% | 75.69% | 60.96% | 16.46% | 73.88% |
| Shortest expanded path | 64.48% | 75.26% | 60.53% | 16.90% | 71.82% |
| Product of step probabilities | 59.45% | 73.21% | 59.27% | 18.95% | 71.82% |
| Sum then classify | 60.48% | 72.43% | 59.27% | 19.73% | 70.79% |
| Mean then classify | 58.31% | 71.70% | 58.29% | 20.46% | 70.45% |
| Product without names | 62.43% | 74.62% | 59.55% | 17.54% | 71.13% |
| Product without values | 61.72% | 74.38% | 59.83% | 17.78% | 72.85% |
| Shuffled outcomes | 55.39% | 72.58% | 58.01% | 19.58% | 68.73% |
| Perfect selection | | 79.44% | | | 78.35% |

* The product beat summation by 0.78 points
  [−0.24, 1.81] but lost to withholding values
  by 1.17 [0.29, 2.07]. Shuffling outcomes cost
  0.63 [−0.49, 1.82]. With just 512 additional
  attempts the product gave 75.26% vs 75.69%
  for first. Withholding names got 75.74% and
  lower 4+. No method advances to live use.
* The feature worker received only displayed
  pairs and expanded paths indexed for matching
  to labels later. Ordinary execution reproduced
  the answers at every path endpoint. Inputs
  to the verifier and to the earlier search
  teacher excluded the evaluated source group.
  Other folds share training data. We used
  the source groups to pair requests. Neither
  model learned on tune. The tune replication
  is a previously used training split.
* We checked directional derivatives and
  repeated the optimizer with a larger limit
  because the sum model's gradient was still
  measurable. Every solve rate on the exclusions
  matched. On tune only the shuffled control
  moved, to 69.07% with the longer window and
  70.10% with the shorter one. No effect on
  the decision.

[Figure](../reports/learning-value-20261221/outcome-and-location.png).
In `checkpoints/learning-value-20261221/` see
`launch/d28bqgrid.py`, `launch/d28bqprep.py`,
`launch/d28bqobs.py`, `launch/d28bqfit.py`,
`launch/d28bqcheck.py`, `d28bq-data.json`,
`d28bq-paths.jsonl.gz`, `d28bq-features.npz`,
`d28bq-results.json`, `d28bq-check-results.json`
and `d28bq.log`. 2026-12-29 Pacific.

## The estimated step risks miss the sites of later repairs

**Do not use the learned risk to localize repairs.**
Only 35.95% of first rejections and 39.87% of
last rejections with a repair had both changed
and retained steps in the aligned context. The
product model put the changed site first in
23.64% and 22.95% of these cases, against 40.40%
and 40.52% for uniform choice among aligned sites.
For the table below, compare one changed site
to one retained site in the same program with
ties worth half.

| Prefer this site | First rejection | Last rejection |
|---|---:|---:|
| Larger learned risk | 39.00% | 35.41% |
| Hide operation names | 40.06% | 37.60% |
| Hide values | 24.85% | 26.12% |
| Shuffled outcomes | 28.33% | 28.83% |
| Leaf | 66.88% | 61.87% |
| Final operation | 18.80% | 19.34% |
| Earlier in execution | 84.88% | 84.32% |

* Compared with hiding values or shuffling
  outcomes, the first-rejection differences
  were +14.15 [2.01, 26.45] and +10.67 [0.26,
  21.37] points. Neither survived clearly on the
  last rejection. Across all first rejections
  with a repair, the model rated a changed step
  riskier than its replacement 53.81% of the
  time. It rated the rejected **program** riskier
  than the corrected one only 37.91% of the time.
  A preference for shorter programs could easily
  hurt when repair means adding a missing step.
* Earlier steps have an advantage by construction.
  The alignment stops at a difference. Retained
  ancestors execute after those children. The
  earliest-step number cannot be read as evidence
  that earliest steps cause most errors.
* We used only the original examples to score
  the archived repairs. The old teacher had
  learned from the mining set including these
  sources. The risk model trained without each
  scored group. This test conditions on how
  that teacher repairs programs. The first
  reader assumed the search and fitted word
  lists matched exactly. Search also enabled
  lifted operations. We verified every learned
  definition against the checkpoint, checked
  the expanded search vocabulary and replayed
  every path after correcting the reader.

[Figure](../reports/learning-value-20261221/outcome-and-location.png).
See `launch/d28brgrid.py`, `launch/d28brfix.py`,
`d28br.log`, `d28brfix.log` and `d28br-results.json`
beside the preceding results. 2026-12-29 Pacific.

## Before removing the advantage of earlier execution

Does the step signal survive comparing only
positions that could **both** have changed?
Use the same repairs and frozen risk models.
Keep the same top-down alignment. Directly
compare children of the same retained parent
when one child's operation changed and another
was retained. This removes ancestor comparisons.
Also compare positions of equal depth in the
old expression, and all pairs in which neither
position is an ancestor of the other. Average
ties at half and give each eligible repair equal
weight. Report eligibility before interpreting
a preference, separately for first and last
rejections.

Check the learned risk, the value and name
ablations, shuffling labels, leaves, and both
orders of execution. Randomizing the order
of independent siblings in a postorder walk
should in expectation give 50% on these
comparisons. Check this exactly by reversing
sibling order and by checking reachability
along every pair of positions. Expect the
earlier-step preference to fall by at least
20 points among siblings. For a localization
claim require a preference of at least 60%
for the risk model with a positive lower bound
over chance and the ablations on both rejection
types. Report source-paired 95% intervals.
Do not try to fit a rule on this diagnostic.
Prefix `d28bs`. 2026-12-29 Pacific.

## Earlier steps only look informative against their ancestors

**The position effect disappears.** With a
comparison between siblings the preference for
earlier steps fell by 40.05 points for first
rejections and 38.87 points for last rejections.
The learned risk still failed to locate the
points of disagreement.

| Steps compared on first rejections | Eligible repairs | Earlier step | Learned risk |
|---|---:|---:|---:|
| All aligned | 35.95% | 84.88% | 39.00% |
| Neither an ancestor | 20.26% | 44.35% | 43.28% |
| Equal depth | 18.95% | 44.83% | 37.93% |
| Same parent | 18.95% | 44.83% | 37.93% |

* On siblings the learned score achieved 37.93%
  [20.69%, 57.14%] for first rejections and
  33.33% [17.65%, 50.00%] for last rejections.
  For last rejections 21.57% of repairs qualified.
  There was little evidence after removing the
  ancestors. These conditional comparisons do
  not support a repair strategy.
* We reproduced all scores for the original
  alignment. Reversing the execution order of
  siblings in the traversal reversed every
  comparison of unrelated branches, giving
  50.00% in expectation. This changes only the
  order in which we visit the expression for
  the diagnostic. Operand order in the actual
  program stays fixed.

[Figure](../reports/learning-value-20261221/step-position.png).
See `launch/d28bsgrid.py`, `d28bs-results.json`
and `d28bs.log` beside the preceding results.
2026-12-29 Pacific.
