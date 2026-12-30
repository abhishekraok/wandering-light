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
