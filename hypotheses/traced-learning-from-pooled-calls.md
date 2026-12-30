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

## Grouping similar requests preserves most of the predictive gain

![Learning action prices from batch counts](../reports/learning-value-20261221/learning-from-batch-totals.png)

**Treat a group as a single lesson.** Predicting
action usage from full per-request counts
reduced log loss by 24.96% from using global
frequencies. At width 8, one count vector per
group at the group's mean features retained
**77.43% of that reduction** on unseen sources
when similar requests were grouped together.
Random groups retained 39.73%. Both approaches
had the same total counts for every action.

| Information and fit | Width 8 | Range over orders | Width 32 | Range over orders |
|---|---:|---:|---:|---:|
| Similar, mean features | 77.43% | 76.50% to 78.40% | 57.47% | 57.17% to 57.94% |
| Similar, divide counts evenly | 76.61% | 75.99% to 76.98% | 55.69% | 54.37% to 56.60% |
| Similar, reallocate by predictions | 80.76% | 79.97% to 81.23% | 62.58% | 61.85% to 63.16% |
| Similar, label a representative | −26.77% | −30.47% to −23.65% | −149.52% | −160.14% to −141.08% |
| Similar, shuffle the totals | −64.98% | −71.04% to −60.30% | — | — |
| Random, mean features | 39.73% | 37.84% to 41.46% | 15.99% | 13.78% to 19.30% |
| Random, divide evenly | 27.47% | 27.17% to 28.06% | 7.65% | 7.48% to 7.94% |
| Random, reallocate | 59.73% | 58.11% to 61.10% | 19.59% | 18.91% to 20.90% |
| Random, label a representative | −95.79% | −105.69% to −86.78% | −256.66% | −262.43% to −246.86% |
| Random, correct dilution | −463.15% | −540.64% to −410.50% | −2599.34% | −2691.72% to −2518.11% |

* Each cell is a share of the reduction from
  global to full. Negative values mean higher
  loss than global frequencies alone. The
  dilution correction recovered the expected
  cross product on an enumeration test.
  Magnifying residuals also magnifies noise
  and generated extreme predictions. A single
  representative with its own counts weighted
  by group size also did poorly.
* At width 8 the group means retained 63.82%
  of standardized feature variance with similar
  requests and 12.34% with random groups. At
  width 32 this fell to 44.39% and 2.93%.
  Group membership used no action labels.
  Only solved requests were eligible.
* At width 8 reallocation improved the share of
  counts placed correctly from 30.58% to 39.35%
  within similar groups and 18.51% to 33.46%
  with random groups. At width 32 the changes
  were 17.57% to 23.02% and 9.59% to 11.71%.
  Overlap credits the smaller of assigned
  and actual counts per request and action.
  Improving attribution within similar groups
  added only 3.33 points over mean features
  on the primary predictive measure.
* Use the simple mean in live search. All
  comparisons here predict the actions of
  successful fixed search on excluded training
  sources. Reproduced ordinary PCG from the
  original answers, exported separate grouped
  training files, checked the sums and verified
  the allocation constraints. Each learner
  reads a single partition. No solve or speed
  claim. No dev or locked test.
* Registration `bb348108`. See
  `d28ls-results.json`, `d28ls.log`,
  `d28ls-0-149-8-near-sums.npz`,
  `d28ls-0-149-8-near-mean.npz`,
  `launch/d28lsteach.py`, `launch/d28lspool.py`
  and `launch/d28lsgrid.py`. 2026-12-30 Pacific.

## Before solving from the group means

Does a summary of actions over related tasks
transfer to search? Freeze the preceding
learners at width 8. Keep the means from
similar groups as the sole primary learner.

* Compare with full per-request labels, the
  global prior, the original fixed solver,
  means on random groups and unrelated shuffled
  totals. Include similar groups with the
  representative control and even division.
  Random reallocation was the strongest
  random rule, so test it as well. At width
  32 test only the mean on similar groups.
  No new function library anywhere.
* Use 100k fixed practice and 100k deployment.
  Keep the same non-tune training folds, names,
  order seeds and practice. Regenerate the
  grouped observations in a separate process
  and refit the primary model per partition,
  checking example coverage, exact parameters
  and program grades independently. Measure
  preparation and fit for the primary rule
  and full counts. Include practice and
  deployment with grading. Report costs
  descriptively. These are separate runs
  for different orders.
* Average each request over orders before
  pairing 95% intervals by source. Report
  variation across orders and results at 4+.
  Expect similar means to retain at least
  75% of the full solve gain over fixed and
  improve on random means and global prices
  with positive lower bounds, without losing
  more than one point to full counts at 4+.
  If this holds, check whether the solver
  still wins when fixed search spends the
  whole training budget too. No dev or locked
  test. Prefix `d28lt`. 2026-12-30 Pacific.
