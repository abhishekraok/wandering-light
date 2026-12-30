# Can the solver learn from one counter per batch?

## Before separating solutions by grouping similar requests

A profiler tells us how often each operation
ran across a batch of solved requests, with
no trace of which request made which call.
Can the solver learn **when** to use an
operation without undoing the aggregation?
Group similar requests before asking for
totals. When the requests look alike, a
group's advice might work well for each
individual. A price model trained on the
group means could be much cheaper to fit.

This changes the [profile experiment](traced-learning-from-call-counts.md).
Here operation names are known, even as their
connection to each request vanishes. There
is no separate record of library use as in
[recovering ingredients](traced-learning-inside-new-functions.md).
[Learning from label proportions](https://proceedings.neurips.cc/paper_files/paper/2023/hash/3085fd61063840fdb2e6eafac58589f8-Abstract.html)
motivates correcting diluted credit from random
groups. [Choosing groups by similarity](https://proceedings.mlr.press/v286/agarwal25a.html)
motivates a second option. Our labels are
variable-length operation counts from search.
Any claim here needs a live solve comparison.

* Take the same verified 100k practice
  solutions outside each training source
  fold. Use base actions without input reads.
  No extra functions, order, internal values,
  per-request lengths or extra hints to the
  grouped learner. Each observation gives
  individual request features and one vector
  of counts for the whole group, including
  zero counts. No request in multiple groups
  within a fit. Hold back the original rows
  until the fit is frozen. Charge practice
  even when the learner sees only totals.
* Use width 8, separately 32. Join leftovers
  to the last full group. Compare partitions
  by uniform shuffle and by greedy neighborhoods
  in ordinary standardized request features,
  starting from the next unused request in
  that shuffle. Seeds 149, 263 and 401 with
  fold offset. Group selection sees request
  features and eligibility only.
* Fit the ordinary PCG classifier with each
  group's sum at its feature mean. Also try
  dividing each sum evenly across its members.
  Starting from this even division, repeat
  allocation in proportion to predicted action
  probabilities and refit three times. The
  allocations must always sum to the observed
  counts. For random groups try correcting
  dilution by scaling the cross product of
  centered features and count residuals
  (subtract the global frequencies times
  each row's mass) by (requests − 1)
  divided by (groups − 1). The estimate is
  unbiased under uniform partition for fixed
  group sizes and centered features. Verify
  that part by enumeration. Keep the mass term
  from even division. This last fit is an
  approximation and can have signed targets.
* Keep the ordinary feature centering, scaling,
  regularization and optimizer throughout.
  Compare global frequencies, separate count
  vectors, and the closest member to each
  center with its own counts weighted by group
  size. The latter control sees extra information.
  Include unrelated shuffled sums at width 8.
  Check the individual fit against ordinary
  code and the grouped sum against the archive.
* Primary diagnostic is the percentage of
  improvement in action log loss over global
  frequencies retained on unseen sources. Score
  against verified solutions from the same
  fixed search only. Pool by action across
  folds, report the mean over shuffles and
  range. Also report feature variance retained
  and the fraction of calls allocated correctly
  by overlap. Those scores do not decide solve rate.
* Predict means of similar requests preserve
  at least 60% of the log loss improvement at
  width 8, at least 15 points more than random
  means. If so use that rule for a live check,
  with the controls above. Also check iterative
  allocation if it improves on similar means by
  five points. Otherwise advance only an option
  clearing 60% on every shuffle. No dev or
  locked test. Prefix `d28ls`. Evidence under
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.
