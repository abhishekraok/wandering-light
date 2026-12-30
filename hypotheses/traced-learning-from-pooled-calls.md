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

## Even division preserved most of the solve gain

![What batch counts teach the solver](../reports/learning-value-20261221/solving-from-batch-totals.png)

**The batch tells the learner where to search.**
Fit on the mean features of similar requests
with their total action counts. On new sources,
solves rose from 69.80% to **73.24%**.
This preserves **78.52%** of the gain from
individual counts. Dividing each total evenly
among the members preserved **90.00%**.
Neither grouped method came within a point
of full supervision on the harder problems.

| Information given to the learner | Solved | 4+ solved | Wrong | Gain retained |
|---|---:|---:|---:|---:|
| Fixed search | 69.80% | 51.83% | 18.36% | 0.00% |
| Global frequencies | 70.63% | 53.79% | 19.14% | 18.89% |
| Mean of a similar group | 73.24% | 56.79% | 19.08% | 78.52% |
| Mean of a random group | 72.17% | 55.38% | 19.19% | 54.07% |
| Reallocate within random groups | 73.00% | 55.85% | 19.01% | 72.96% |
| Mean of a wider similar group | 72.79% | 55.95% | 19.03% | 68.15% |
| Even division within similar groups | 73.75% | 57.26% | 18.72% | 90.00% |
| Individual counts | 74.18% | 58.57% | 18.85% | 100.00% |

* Similar means gained 3.44 points [+2.15,
  +4.74] over fixed, 2.61 [+1.54, +3.71]
  over global and 1.07 [+0.42, +1.73] over
  random means. Solves ranged from 72.82%
  to 73.55% across orders. The gain over
  reallocating random totals was uncertain
  at 0.24 points [−0.45, +0.93]. Shuffled
  totals solved 67.66% and giving a single
  representative's actual counts 68.87%.
* Means lost 1.78 points [−2.97, −0.61]
  to individual counts at 4+, missing the
  registered threshold. The secondary even
  division gained 0.50 points [+0.11, +0.91]
  over means overall but lost 1.31 points
  [−2.59, −0.05] to individual counts at 4+.
  The action prediction comparison favored
  means slightly. Keep individual supervision
  when available. No longer fixed comparison.
* With practice, preparing the totals, fitting
  and deployment through grading, the mean
  learner took 207.54 CPU seconds and 32.19
  elapsed. Full counts took 204.19 and 31.71.
  Preparation and fitting alone took 2.69
  and 2.94 versus 2.59 and 2.80. Descriptive
  medians of summed fold clocks with shared
  original practice. No evidence of cost savings.
* Same 100k attempts in each phase, fixed
  vocabulary and training exclusions. Width 8
  or 32 in wider groups. Each request gets
  its average outcome across orders before
  pairing 95% intervals by source. Verified
  preparation, matching parameters on refit,
  coverage, repeated controls and program
  grades independently. No dev or locked test.
* Registration `37daafb9`. Under
  `checkpoints/learning-value-20261221/` see
  `d28lt-results.json`, `d28lt-bills.json`,
  `d28lt.log`, `d28lt-cells.log`,
  `launch/d28ltgrid.py`, `launch/d28lspool.py`
  and `launch/d28lsteach.py`.
  2026-12-30 Pacific.

## Before choosing groups using earlier totals

**Can a learner design a better batch for
itself?** The earlier grouping only knew what
each problem looked like. Two problems with
different features may need the same actions.
Try grouping by what the learner expects to
do on each one.

* Use the same fixed practice, excluded
  training sources, orders, width 8 and
  PCG settings. No inventions. Set aside a
  seeded quarter of the requests with verified
  solutions, rounded down to full groups.
  Group just those by nearest standardized
  request features, and use their total
  action counts with even division to predict
  probabilities on the remaining requests.
  The pilot never sees individual assignments.
  Fit no part of this on the evaluation folds.
* Ask for the remaining totals in groups
  formed by the same nearest neighbor rule
  on a new representation. Concatenate request
  features and square roots of predicted
  action probabilities after centering each
  block and giving it unit mean squared norm.
  Also use the predictions alone. Compare
  features alone with and without the pilot
  split. Shuffle the predictions across the
  remaining requests as a control. Use the
  same pilot, order of anchors and feedback
  budget. Cover each problem exactly once.
* For the final fit give the learner only the
  features, group assignment and summed counts
  per group. Try even division first, then the
  mean feature rule and the earlier iterative
  redistribution. Measure the overlap with
  true action counts, loss on actions of new
  verified programs and retention of the
  reduction in loss from global to individual
  supervision. Check the original partition,
  inputs to both fits, total counts, fixed
  controls and group assignments independently.
* Predict the combined representation keeps
  at least two points more of the loss
  reduction under even division than both
  feature controls. Require a positive 95%
  lower bound on the change against both,
  a lead over shuffling, and no loss on 4+
  before a solve comparison. Pair by source
  after averaging across orders. Look for
  this same pattern separately with iteration.
  A prediction gain can still hurt search.
  No dev or locked test. Prefix `d28mt`.
  2026-12-30 Pacific.

## A pilot loses valuable neighbors

![Grouping by an earlier prediction of demand](../reports/learning-value-20261221/forming-groups-with-earlier-predictions.png)

**Group the full set by request features.** A
pilot with a quarter of the feedback allowed
the learner to group the rest by their expected
actions. With even division, adding this
information retained 73.49% of the predictive
gain from individual feedback. Grouping by
request features from the start retained 76.61%.

| Formation rule | Divide evenly | Divide on 4+ | Mean features | Iterate | Iterate on 4+ |
|---|---:|---:|---:|---:|---:|
| Features throughout | 76.61% | 78.16% | 77.43% | 80.76% | 80.08% |
| Features after pilot | 73.35% | 74.90% | 75.27% | 79.29% | 76.97% |
| Add shuffled predictions | 59.23% | 61.65% | 66.85% | 74.02% | 72.85% |
| Predictions alone | 72.04% | 72.62% | 73.22% | 77.52% | 75.58% |
| Add predictions | 73.49% | 76.36% | 74.57% | 78.55% | 78.52% |

* The pilot prevents choosing neighbors
  across the split. With that restriction
  held fixed, adding predictions gained
  0.14 retention points [−0.56, +0.83].
  Against grouping throughout the change
  was −3.11 [−4.21, −2.01]. With iteration
  these changes were −0.74 [−1.70, +0.20]
  and −2.21 [−3.68, −0.71]. Intervals are
  paired 95% by source after averaging orders.
* Under even division the combined rule
  assigned 28.90% of action mass correctly
  versus 28.53% after splitting by features
  alone and 30.58% without splitting.
  Under iteration the rates were 37.82%,
  38.59% and 39.35%. Every percentage in
  the table measures retained reduction in
  action log loss against global frequencies.
  Full detail reduced the loss by 24.96%
  overall and 20.99% on 4+.
* Reproduced the prior control, checked
  the pilot fit, group membership, reported
  totals and assignment mass. One group
  per practice solution. No live search,
  dev or locked test. Registration `d5dd676c`.
  See `checkpoints/learning-value-20261221/`
  for `d28mt-results.json`, `d28mt.log`,
  `launch/d28mtgrid.py`, `launch/d28mtplan.py`,
  `launch/d28lspool.py` and `launch/d28lsteach.py`.
  2026-12-30 Pacific.

## Before crossing two reports of the same practice

**Can a learner tell which actions an individual
program must have used from overlapping batch
totals?** The minimum count across reports
bounds the true count from above, as in the
[Count-Min sketch](https://www.cs.yale.edu/homes/aspnes/pinewiki/attachments/DataStreamComputation/count-min.pdf#page=7).
The totals also imply lower bounds. If the other
members could account for at most one of three
uses of an operation, this member must account
for at least two. Updating such bounds can teach
exact counts without guessing how similar two
requests are.

* Keep the previous practice, source exclusions,
  menu, fit and width 8 control across orders.
  Spend **exactly the same number of integer
  counters**. Allocate half the reports to
  groups formed by nearby features, the rest
  to groups crossing those. Each new group
  takes at most one member from each earlier
  group. Use balanced group sizes. Count each
  practice solution in both partitions. Compare
  random first groups, independent random
  partitions without the crossing constraint,
  and a third partition with the same combined
  allowance, using nearest features first
  and independent random groups after that.
* The feedback is denser. Count assignment
  requires more work by the teacher. Compare
  compressed bytes as well as the common fixed
  storage of unsigned 16-bit counters. Both
  parties can regenerate the groups from
  requests and shared randomness. Neither
  fitting nor grouping may use individual
  action assignments. Those become visible
  to the audit after each fit. Keep the
  original totals of every action.
* Start from zero and the minimum of the
  corresponding totals. Simultaneously
  tighten each interval using the upper and
  lower bounds on the other members of each
  group until stable or 64 updates. Report
  how many occurrences are certified, how
  often the complete action profile is fixed,
  and errors on either bound. On the remaining
  mass, estimate a fractional assignment by
  alternating rescaling to each group total
  for 32 rounds, starting uniformly on all
  remaining possible uses. Report any
  discrepancy and overlap with actual usage.
  Compare fitting on the upper bound rescaled
  to preserve each operation's total, and
  even division or iterated redistribution
  with the original disjoint reports. Recheck
  every packet and control.
* Predict at least 30% of occurrences fixed
  and at least 85% retention of the action
  loss reduction from individual supervision
  for the crossed nearest groups with rescaling.
  Require three points more retention than
  even division, a lead over its iterative
  alternative with a positive paired 95% lower
  bound, and no loss at 4+ against either
  before a live test. Measure by the same
  generating-source analysis. No new task
  search, dev or locked test here. Prefix
  `d28mu`. 2026-12-30 Pacific.

## Overlap improves prediction with few exact assignments

![Action prediction from intersecting group totals](../reports/learning-value-20261221/crossing-batch-counts.png)

**Ask about the same solutions in different
groups.** With two partitions we could prove
only 8.90% of the uses of operations and
retain 83.13% of the predictive improvement
from individual counts. Both predictions
were high. Yet the gains over both disjoint
controls cleared the threshold for a live test.

| Grouping and assignment | Mass certified | Assigned correctly | Gain kept | Kept at 4+ | Compressed bytes |
|---|---:|---:|---:|---:|---:|
| Disjoint, divide | 0.00% | 30.58% | 76.61% | 78.16% | 44.97% |
| Disjoint, refit | 0.00% | 39.35% | 80.76% | 80.08% | 44.97% |
| Random then crossed | 6.90% | 33.16% | 49.58% | 53.61% | 74.75% |
| Independent random | 7.48% | 33.58% | 49.96% | 54.37% | 74.96% |
| Similar then crossed, minimum | 8.90% | 34.91% | 72.11% | 76.29% | 70.17% |
| Similar then crossed, rescale | 8.90% | 45.92% | 83.13% | 87.63% | 70.17% |
| Similar then random twice, rescale | 23.51% | 57.44% | 87.79% | 92.36% | 88.40% |

* Gain kept measures reduction in action log
  loss between the global and individual fits.
  Two partitions with similar groups first
  and rescaling gained 6.52 retention points
  [+5.22, +7.85] over division and 2.36
  [+0.50, +4.41] over refitting. At 4+ the
  differences were 9.47 [+6.72, +12.30] and
  7.55 [+3.75, +11.88]. The third partition
  design gained 7.03 [+4.97, +9.25] over
  refitting overall. Paired 95% by source
  after averaging orders.
* Certified mass is the sum of the lower
  bounds as a share of actual uses. The
  fraction of uses with both bounds equal
  was 8.54% with the two proposed partitions
  and 23.24% with three. Complete profiles
  were fixed for 0.01% and 0.02% respectively.
  Verified the intervals on exhaustive small
  binary assignments and actual practice.
  No bound failed. After rescaling, the
  largest absolute discrepancy summed
  within a partition averaged 0.26% and
  0.22% of mass. Less than 0.01% of mass
  fell outside the bounds. Using only
  rescaled minima with three partitions
  retained 70.07% of the predictive gain.
* All methods send 12.46% of the individual
  unsigned 16-bit counters. Bytes compare
  zlib level 6 on the counts alone to
  compressed individual counts. The crossed
  reports cost 156.05% of disjoint bytes
  and the three partitions cost 196.60%.
  They also tally each use more often.
  These comparisons assume shared features
  and seed. No timing or solve claim.
* Registration `eee82bac`. Recovered disjoint
  fits and prior scores. Under
  `checkpoints/learning-value-20261221/`
  see `d28mu-results.json`, `d28mu.log`,
  `launch/d28muplan.py`, `launch/d28mugrid.py`,
  `launch/d28mtgrid.py`, `launch/d28lsteach.py`
  and `launch/d28lspool.py`. 2026-12-30 Pacific.

## Before solving with overlapping totals

**Does the improvement in action prediction
reach programs on new sources?** Keep the same
100k practice and deployment limits, primitive
vocabulary, exclusions and order seeds. Use the
previous fixed, global, individual and even
division deployments. Add the disjoint refit,
two crossed partitions of which the first
groups similar requests, and secondarily
three partitions. Rescale the crossed estimates
as above. Reconstruct the fits from group
reports, check coverage and regrade all
returned programs. Use the same paired
95% intervals by source after averaging orders.

Predict the two partitions retain at least 90%
of the individual solve gain over fixed, come
within a point of individual solves on 4+,
and add at most half a point of wrong answers
over individual overall. Credit overlap over
division only for a gain of at least half a
point with positive lower bound overall and
no 4+ regression against either disjoint
control. Track all arms, including losses.
No timing claim. Separate cores, training
sources only. Prefix `d28mv`. 2026-12-30 Pacific.

## Before choosing totals for the model to be fitted

**Can we ask a teacher for just the totals a
prediction rule needs?** A linear softmax
policy fits operation counts Y from standardized
questions X. Apart from the global counts, the
part of the loss involving which labels were
seen depends only on XᵀY. The remaining part
uses the per-question mass, the total number
of operations. See also [updating from old
predictions](traced-adapting-from-predictions.md).
An exact profile could be unnecessarily hard
to recover.

Write B for a binary matrix whose columns
select groups of requests. The answer is BᵀY.
If X is in the column span of B we have XᵀY
exactly. Otherwise choose B to approximate X
and replace Y in the fit by its least squares
projection on B. This retains the association
of actions with the part of X we can represent.
It is an approximation to the fitting objective.
Entries can be negative. Project the implied
row masses onto the nonnegative simplex with
the known total. Add each mass correction
distributed according to the global frequencies.
No actual per-question masses are available.
This procedure agrees with even division on
disjoint groups.

* Use the same exclusions, practice and primitive
  prices as above. One group contains everyone.
  Candidate groups compare one public feature
  to its mean or a decile, taking the smaller
  side with at least eight members. Repeatedly
  take the candidate that most reduces squared
  residual in X after refitting the projection.
  Stop at the width 8 counter limit including
  the first report. Also inspect the prefix at
  the width 32 limit. This deterministic choice
  sees no labels.
* For controls permute memberships of the whole
  design with the earlier order seeds. Compare
  also the two and three partition designs with
  this estimator, and the previous rescaling
  estimator on the same totals. Check on
  disjoint groups and on synthetic inputs in
  the span. Verify the totals and projected
  moments independently. After freezing the
  fits, measure feature energy explained, error
  in XᵀY and in mass, negative assignment
  weight and action log loss on excluded
  sources. Count total teacher additions and
  compressed counter bytes. Also try an
  alternative greedy choice that spends at
  most three tallies per request on average
  including the global total. Charge each
  step at most its equal share of remaining
  additions, rounded down. Include whole
  neighborhoods from the previous width 8
  partition as candidates in this alternative
  to allow it to fill the budget.
* Expect the unrestricted feature questions
  to retain at least 90% of the predictive
  gain from individual profiles. Advance for
  a live comparison if they exceed the three
  partition rescaling fit by two retention
  points with positive lower 95% bound and
  no loss at 4+. Prefer the limited alternative
  if within two points of the unrestricted
  rule overall and at 4+. Pair by generating
  source after averaging orders. Distinguish
  prediction from teacher work and live
  solves. Training only. Prefix `d28mw`.
  2026-12-30 Pacific.

## Choose groups for the features the learner uses

![Action prediction from feature totals and the teacher work needed](../reports/learning-value-20261221/counting-for-the-features.png)

**Projection worked when we could choose
what to measure.** Designing groups from
the questions kept 93.23% of the action
prediction improvement. Shuffling those
memberships kept 26.03%. But the reports
were expensive to make and compress. The
alternative limiting teacher work retained
only 78.66%.

| Membership | Feature variation captured | Moment error | Gain kept | Kept on 4+ | Bytes | Tallies |
|---|---:|---:|---:|---:|---:|---:|
| Disjoint similar | 63.82% | 27.12% | 76.61% | 78.16% | 44.97% | 100.00% |
| Similar and crossed | 57.04% | 32.45% | 70.03% | 70.69% | 70.17% | 200.00% |
| Similar and random twice | 53.35% | 35.45% | 67.43% | 68.83% | 88.40% | 300.00% |
| Shuffled design | 12.37% | 87.95% | 26.03% | 25.60% | 225.82% | 3140.82% |
| First quarter of feature questions | 73.12% | 24.17% | 67.00% | 69.90% | 60.79% | 930.84% |
| Limit the teacher work | 68.54% | 25.92% | 78.66% | 81.33% | 64.21% | 297.29% |
| Design for features | 93.83% | 8.12% | 93.23% | 94.06% | 213.86% | 3154.19% |

* Compared with [rescaling on three
  partitions](#overlap-improves-prediction-with-few-exact-assignments),
  feature questions gained 5.44 points
  [+3.46, +7.32] in retained reduction in
  action log loss and 1.70 [−3.10, +5.67]
  on 4+. Intervals are 95% paired by
  generating source after averaging orders.
  With the same three partitions the
  projection kept only 67.43% versus
  87.79% from fitting the counts to each
  group in turn. Use the design for the
  next diagnostic.
* The error in summed standardized features
  for each operation is the relative Frobenius
  error of XᵀY. With the design, absolute
  error in per-question mass totaled 29.24%
  of all uses. Negative entries in the
  projected targets amounted to 53.50%.
  They encode signed contributions to the
  fitting objective. They cannot be read
  as guesses at the underlying counts.
* Bytes are zlib level 6 relative to compressed
  individual counts. Tallies count additions
  per actual action relative to one per use.
  The limited rule capped total memberships
  across requests and reached 299.58%.
  The short prefix takes 3.07% of individual
  counter space, the rest 12.46% each. Shared
  features and random seeds assumed. Computing
  the questions also costs work. No time or
  solve result here.
* Verified group sums, projection identities,
  signed moments, synthetic exactness in the
  span, original disjoint weights within
  tolerance and prior rates. Registered in
  `36352bd2`. See
  `checkpoints/learning-value-20261221/`
  for `d28mw-results.json`, `d28mw.log`,
  `launch/d28mwgrid.py`, `launch/d28mwplan.py`,
  `launch/d28mugrid.py` and `launch/d28muplan.py`.
  2026-12-30 Pacific.

## Before solving from feature totals

Use the same primitive prices, practice,
deployment at 100k attempts, training
exclusions and three orders. Use the saved
fixed, global, individual, even division
and three partition deployments. Compare
the designed questions with their shuffled
control and the limited variant. The design
is deterministic. Verify its parameters
are the same for all orders and deploy
once per fold. Refit from reports alone,
replay grades and pair 95% intervals by
source after averaging orders.

Predict retention of at least 90% of the
individual solve gain over fixed, a loss
of at most one point overall and on 4+
against individual counts and less than
half a point more wrong overall. Require a
positive lower bound against rearranged
questions. Expect similar solves to
three partitions, reporting any loss.
Even successful retention leaves an
expensive teacher. No timing claim,
dev or locked test. Prefix `d28mx`.
2026-12-30 Pacific.

## Overlap keeps most of the gain and misses longer programs

![Solves on new program sources with the same number of counters](../reports/learning-value-20261221/solving-from-intersecting-groups.png)

**Use even division for a simple learner of
batch totals.** The best point estimate with
overlap was 74.02% solved, keeping 96.30% of
the gain from individual counts. Its advantage
over even division was uncertain and the latter
took about half the compressed bytes. When
available, keep individual counts for the
longer problems.

| Teaching signal | Solved | Solved on 4+ | Wrong | Solve gain kept |
|---|---:|---:|---:|---:|
| Fixed search | 69.80% | 51.83% | 18.36% | 0.00% |
| Global frequencies | 70.63% | 53.79% | 19.14% | 18.89% |
| Disjoint, even division | 73.75% | 57.26% | 18.72% | 90.00% |
| Disjoint, refit | 73.55% | 57.21% | 18.95% | 85.56% |
| Similar and crossed | 73.88% | 57.26% | 18.61% | 92.96% |
| Similar and random twice | 74.02% | 57.12% | 18.64% | 96.30% |
| Individual counts | 74.18% | 58.57% | 18.85% | 100.00% |

* With two partitions, solves gained 4.08
  points [+2.80, +5.38] over fixed. Compared
  with even division the gain was 0.13
  [−0.35, +0.62] and against refitting it was
  0.32 [−0.19, +0.85]. Against individual
  counts, the loss on 4+ was 1.31 points
  [0.09, 2.54]. Wrong answers changed by
  −0.24 points [−0.83, +0.34] overall.
* With three partitions the changes in solves
  were +0.28 [−0.26, +0.81] against division
  and −0.16 [−0.75, +0.42] against individual
  counts. On 4+ the latter gap grew to −1.45
  [−2.66, −0.28]. Paired 95% by generating
  source after averaging over orders. Neither
  rule clears the solve screen.
* Regenerated all new policies solely from
  reports. Recovered previous scores, verified
  exclusions and regraded every deployment.
  Same 100k attempt limit, no timing, dev or
  locked test. Registered in `d061a1a7`. See
  `checkpoints/learning-value-20261221/` for
  `d28mv-results.json`, `d28mv.log`,
  `d28mv-cells.log`, `launch/d28mvgrid.py`,
  `launch/d28ltgrid.py`, `launch/d28mugrid.py`
  and `launch/d28mncell.sh`. 2026-12-30 Pacific.

## Better action predictions did not mean better solutions

![Solves and compressed bytes for reports designed for the learner](../reports/learning-value-20261221/choosing-totals-for-solving.png)

**Limit the teacher work if using feature
totals.** The limited teacher reached
74.02% overall. It used 64.21% of the
compressed bytes of individual reports, but
still took 297.29% as many tally operations.
Even division of disjoint totals remains a
reasonable simpler choice.

| Counts | Solved | Solved on 4+ | Wrong | Solve gain kept |
|---|---:|---:|---:|---:|
| Fixed search | 69.80% | 51.83% | 18.36% | 0.00% |
| Even division | 73.75% | 57.26% | 18.72% | 90.00% |
| Similar and random twice | 74.02% | 57.12% | 18.64% | 96.30% |
| Shuffled design | 72.63% | 55.81% | 18.46% | 64.44% |
| Full feature design | 73.79% | 57.02% | 18.80% | 91.11% |
| Limited teacher | 74.02% | 57.49% | 18.43% | 96.30% |
| Individual counts | 74.18% | 58.57% | 18.85% | 100.00% |

* The full design gained 1.17 percentage
  points [+0.18, +2.18] over shuffling and
  changed solves by −0.23 [−0.79, +0.34]
  versus three partitions. Against individual
  counts the changes were −0.39
  [−0.97, +0.19] overall and −1.54
  [−2.69, −0.43] on 4+. The limited rule
  changed these to −0.16 [−0.82, +0.52] and
  −1.08 [−2.37, +0.23]. Both missed the
  one point margin on longer programs.
  Paired 95% by source after averaging
  orders. The limited rule has no matched
  shuffled control.
* The [prediction study](#choose-groups-for-the-features-the-learner-uses)
  put the full design ahead of limited by
  14.57 points of retained log loss reduction.
  No sign this translated into better search.
  A better target could be the ordering of
  plausible programs at the search boundary.
  Stop designing groups solely for the
  aggregate prediction loss.
* Rebuilt all new prices from aggregate
  reports, matched full design weights across
  orders, checked exclusions, recovered
  controls and regraded all deployments.
  Primitive prices at 100k attempts. No time
  comparison, dev or locked test. Registered
  in `a61ed86b`. See
  `checkpoints/learning-value-20261221/` for
  `d28mx-results.json`, `d28mx.log`,
  `d28mw-results.json`, `launch/d28mxgrid.py`,
  `launch/d28mvgrid.py`, `launch/d28mwplan.py`,
  `launch/d28mwgrid.py`, `launch/d28ltgrid.py`
  and `launch/d28mncell.sh`. 2026-12-30 Pacific.
