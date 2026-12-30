# Can earlier searches teach us which ones to repeat?

## Before predicting the value of a fresh run

[Replaying an update](learning-to-replay-search-decisions.md)
often predicts an individual outcome well
and still misses the ranking between similar
updates. Can a **small random correction**
recover an accurate comparison? Try to learn
where old policies tend to be surprised,
using their own outcomes on the same problems.
The idea combines [active testing](https://proceedings.mlr.press/v139/kossen21a.html)
and [prediction-powered inference](https://arxiv.org/abs/2301.09633).
We want to reduce the marginal cost of checking
a new policy when earlier results exist. No
change to the solver, or claim that the archive
is free to build.

### A measured correction

Let f be a fixed prediction of a new solve
y and let I be an independent draw with
inclusion probability p for each request.
Run the new policy only if I = 1. Average

    f + I (y − f) / p.

For a fixed new policy and benchmark this has
the correct mean. Its variance is the sum of
(1/p − 1)(y − f)² divided by the squared
benchmark size. For pairwise differences use
the **same draws** and the difference of
residuals. This measures sampling uncertainty
on a fixed panel. It says nothing about how
another set of problems will behave.

### Learn where prediction fails

* Use the same old policies and held-out
  families as in the replay study, at each
  attempt limit. Within a set of old policies,
  take turns hiding one and predicting its
  grade from the other votes. Record squared
  errors. Group by whether those votes all
  succeeded, all failed or differed, whether
  returned programs differed (including
  abstention), and quartile of mean execution
  count. Pool across requests. Smooth each
  group toward the global mean with 32
  observations. Predict the risk for the
  new policy from only old results. Neither
  grading the target nor running it enters
  the allocation.
* Aim for 20% each of requests and executions,
  predicting work by mean previous executions
  per request. Minimize the expected variance
  proxy with inclusion probabilities proportional
  to the square root of risk divided by a
  nonnegative combination of unit and execution
  cost. Enforce both expected limits on old
  costs. Use a floor of a quarter of the
  requested fraction and a ceiling of one.
  Share this schedule across the hidden family.
  Check 5% and 50%. These are expected budgets.
* Use calibrated replay for f. Compare using
  votes, the ordinary grade, uniform sampling
  for each prediction, allocating by cost alone,
  and by vote variance plus a quarter of its mean
  as a floor. Check estimating risk without
  separating program disagreements and without
  separating work. Also check uniform work in
  allocation. Withhold the whole family from the
  plan and freeze before computing residuals.
  Verify the variance formula independently,
  including a nonconstant cost and paired draws.

### Decision

* Report actual expected execution and attempt
  fractions under each new solver, and exact
  variance reduction vs uniform sampling using
  the same **actual expected executions**,
  matching each policy or pair separately.
  Compare also at equal expected requests
  and the nominal budget. Sum variances before
  taking ratios. Report how often comparisons
  go the right way on simulated assignments,
  splitting ties. Use seed 0. Decisions remain
  paired by problem. Reconcile every score
  with independent grades from the replay.
* Expect the biggest opportunity in close
  policy comparisons. Require at least 25%
  lower paired variance at 20% than uniform
  comparisons with both vote and replay,
  for both matching rules at one limit.
  Require gains across families vs votes,
  no loss at the other limits against votes
  and an advantage over the simpler allocation
  rules to credit learning. Also consider
  single score estimation with the same
  criteria. If a simpler rule suffices,
  prefer it. A timing or transfer claim needs
  fresh measurements. No tuning or grading
  on dev or test. Prefix `d28sc` under
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.

## Old grades and execution counts suffice for active evaluation

![Variance reduction and ranking accuracy](../reports/learning-value-20261221/spending-less-to-compare-searches.png)

**Take the simple version to another problem
and to timing.** Hide each earlier policy in
turn to measure its prediction errors. Group
by old grades and work, dropping the check for
different programs. Use old vote fractions to
predict scores. For comparing policies the
two predictions cancel. The remaining gain
comes entirely from choosing the subset.

| Less paired variance with grades and work | 10k | 50k | 200k |
|---|---:|---:|---:|
| vs uniform, equal expected requests | 28.31% | 38.97% | 31.62% |
| vs uniform, equal expected executions | 29.27% | 39.45% | 32.29% |
| vs uniform, equal expected attempts | 25.82% | 32.88% | 26.87% |
| vs uniform with replay, equal expected executions | 17.87% | 29.03% | 18.43% |
| vs uniform with replay, equal expected requests | 16.77% | 28.64% | 17.80% |

* At 50k this rule beat uniform selection
  in each withheld family. Matching expected
  executions, variance fell 32.49% for the
  alternative fits, 25.72% for budget
  objectives and 78.43% for the penalties.
  Simulated ordering accuracy went from
  70.30% to 74.19%. For **one** policy's
  score the reduction vs uniform with votes
  was 41.17%. The sampling uncertainty is
  about a fixed panel of training requests.
* At 50k, adjusting both the sampling and
  the estimates using old program identities
  and replay reduced paired variance 38.57%
  vs uniform without replay. Keeping replay
  but dropping the identity feature from the
  sampler gave 40.34%. Allocating on vote
  variance alone gave 36.66%. Ignoring work
  in the budget consumed 27.53% of executions
  on 20% of requests, leaving only 7.30%
  less variance at matched executions with
  votes. Using work alone under both quotas
  reduced to uniform sampling.
* With grades and work the paired reduction
  at 50k vs uniform, matching executions,
  was 31.96% at the 5% target and 53.85% at
  50%. The nominal 20% cost is an expectation.
  Individual draws can exceed it. These comparisons require
  previous grades. No solver improvement or
  timing claim.
* Froze allocations by family before assessing
  the hidden residuals. Verified the mean and
  variance on an exhaustive small example with
  unequal work and paired draws. Reconciled
  every solve rate and replay error with the
  previous independent audit. No tune, dev or
  test. Registration `b8ac7036`. See
  `d28sc-frozen.json`, `d28sc-results.json`,
  `launch/d28sclib.py`, `launch/d28scgrid.py`,
  `launch/d28scscore.py` and
  `launch/plot-spending-less-to-compare-searches.py`.
  2026-12-30 Pacific.

## Before checking transfer to typed chains

* Keep the simpler rule fixed. Predict the
  risk of a fresh run by past errors within
  grade categories and cost quartiles.
  Keep the same smoothing, spending limits
  and floors. Learn only from earlier results
  on the same panel. Use both [typed
  streams](learning-by-refitting-search-prices.md#before-separating-what-the-forecast-improves-from-what-search-needs).
  Their inputs are shared. Treat them as
  paired settings. Use the final half only,
  where each policy has a fixed history and
  the selection cannot change what it learns.
* Use the policies exchanging local or total
  probability by source type, return type or
  type pair as the earlier experiments. Compare
  all combinations of the online estimate and
  logistic fit with the two histories as the
  new policies. As a separate stress test,
  compare the policies swapping probabilities
  after randomly reassigning types with the
  **same** earlier experiments. Use primitive
  calls for work. Verify paths and reproduce
  the previous rates. Freeze the allocation
  before reading the new policies' outcomes
  for scoring.
* Compare uniform, the proposed rule, grade
  variance, the full grouping, dropping the
  cost groups and equal costs in allocation.
  Reuse the exact variance and simulated rank
  comparison. Expect at 20% at least 20% lower
  paired variance vs uniform at equal expected
  calls and requests on both ordinary tests,
  with no loss on either stress test at equal
  expected calls. Report 5% and 50% sensitivity.
  No change to the plan for the stack timing.
  No dev or test. Prefix `d28sd`.
  2026-12-30 Pacific.
