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

## The selection rule transfers to typed chains

![Spending the evaluation budget on typed search](../reports/learning-value-20261221/active-comparisons-on-typed-chains.png)

**Keep using grades and work.** Against uniform
sampling at equal expected calls, the variance
of the estimated solve difference between
fitting rules fell 68.80% and 56.27%. Holding
expected requests equal instead, it fell
68.82% and 56.29%. Simulated ordering accuracy
rose from 84.22% to 92.24% and from 77.29%
to 86.63%. These streams share inputs and
use fixed histories during evaluation.

| Reduction at equal expected calls | First | Second |
|---|---:|---:|
| Fitting rules, target 5% | 57.87% | 46.25% |
| Fitting rules, target 20% | 68.80% | 56.27% |
| Fitting rules, target 50% | 81.05% | 70.82% |
| Shuffled types, target 20% | 62.53% | 63.70% |
| Single score, fitting rules, target 20% | 66.91% | 54.21% |

* Allocation on vote variance alone beat
  the learned rule slightly on the shuffled
  comparisons. Treating calls as equally
  expensive across requests was also
  competitive on these streams. At the
  20% request target it used 22.36% and
  21.83% of calls for the regular comparisons.
  For the stack this simpler rule was weaker.
  These are estimates of precision for a given
  workload. Time remains to be measured.
* Verified the old and new paths, matched the
  earlier full solve rates and checked fixed
  allocation costs. The initial report sized
  the request fractions by the comparisons
  even for a single policy. This stopped
  aggregation before any results. Corrected
  the vector lengths without changing the
  schedule. In the stack comparison the two
  widths were equal and all entries identical.
* Registered in `d0b5d7d4`. See
  `d28sd-frozen.json`, `d28sd-results.json`,
  `launch/d28sdgrid.py`, `launch/d28sdfix.py`,
  `launch/d28sdvariance.py` and
  `launch/plot-active-comparisons-on-typed-chains.py`.
  No tune, dev or test. 2026-12-30 Pacific.

## Before stabilizing the amount of work

Independent selection can spend too much
on a particular draw. Order requests by past
mean work. Use [ordered pivotal
sampling](https://arxiv.org/abs/1211.5442)
at exactly the inclusion probabilities just
tested. Compare the learned rule and uniform,
also with a shuffled ordering (seed 0).

Take the next two fractional inclusion weights
u and v. Move to a random endpoint of the
line with that sum in the unit square,
preserving both expectations. At least one
weight becomes zero or one. Carry the other
one forward if fractional. Round the last
fractional weight at random. Every prefix
of the order gets its expected size rounded
up or down. Sort **decreasing** by predicted
cost. Summing prefix differences times drops
in cost bounds the discrepancy in planned
work by the maximum individual cost. Actual
costs can change with the new policy.

* Compute exact variances for any fixed marks
  z on the selected units. Each step's change
  in the weighted sum has conditional mean
  zero and variance min(uv, (1−u)(1−v))
  times the squared difference in marks.
  Track the first two moments of the remaining
  unit's mark to average over its identity.
  Check by exhaustive enumeration on small
  problems. Verify the prefix and weighted
  work bounds on simulated schedules, also
  with probability one and noninteger totals.
* Use the previous frozen inclusion probabilities,
  old work and graded outcomes on both machines.
  Compare to the exact independent calculations.
  Report the standard deviation of the share of
  **actual** executions, attempts and primitive
  calls for pairs of new policies. Compare
  the variance of the estimated solve difference
  on the same pair (marks equal individual
  differences divided by inclusion probability).
  Pool by summing variances before ratios.
  Also check using known grades alone
  to correct the estimate for individual scores.
  Check the earlier independent calculations
  against the original summaries.
* At 20% expect the ordered design to cut
  standard deviation of actual execution
  share at least 25% vs independent draws
  for each stack limit and of actual call
  share on both typed streams. Require no
  more than 5% higher paired variance in
  each and gains over uniform sampling.
  Inspect stress cases, 5% and 50%.
  Use ordered sampling for timing if it
  passes. Otherwise keep the independent
  design and report realized costs. No tune,
  dev or test. Prefix `d28se`.
  2026-12-30 Pacific.

## Ordering by past work stabilizes actual work

![Predicting and controlling the spread of repeated work](../reports/learning-value-20261221/stable-budget-for-comparisons.png)

**Use ordered draws.** At the 20% target on
the stack, ordering by previous work cut
the standard deviation of execution share by
at least 74.00% and of attempts by at least
64.94%. Shuffling before pairing gave much
smaller gains. On typed chains, call spread
fell at least 95.31%. The largest increase in
the variance of solve differences was 4.68%
on the first typed stream. This is close to
the 5% cutoff.

| At 20% | Spread before | With order | Paired variance vs independent | vs ordered uniform | Single vs ordered uniform |
|---|---:|---:|---:|---:|---:|
| Stack 10k | 1.36% | 0.29% | −1.55% | −28.66% | −30.48% |
| Stack 50k | 1.59% | 0.41% | +0.01% | −38.91% | −41.37% |
| Stack 200k | 1.94% | 0.50% | −1.32% | −32.07% | −33.31% |
| Typed, first | 1.14% | 0.04% | +4.68% | −66.36% | −65.45% |
| Typed, second | 1.14% | 0.05% | −1.00% | −54.34% | −53.86% |

* The first columns compare independent and
  ordered draws at the same learned probabilities.
  The final columns compare ordered designs at
  the same request target with vote correction.
  All estimates use the exact variance averaged
  across individual solvers or pairs. Spread
  takes the square root and measures the portion
  of the full execution count or call count.
  The guarantee concerns planned cost alone.
  For example at 50k, spread in planned work
  was 0.08% vs 0.41% on the actual executions.
* The shuffled type stress test also cut
  comparison variance by 60.61% and 63.56%
  vs ordered uniform. At 5% and 50% the gains
  held in every setting. All earlier
  independent calculations matched, along
  with exhaustive small problems, simulations
  of joint selection and checks of every
  prefix and planned cost bound sampled.
* Registered in `dc96a03b`. See `d28se-results.json`,
  `launch/d28sepivot.py`, `launch/d28segrid.py`
  and `launch/plot-stable-budget-for-comparisons.py`.
  Reused training archives. No tune, dev or test.
  2026-12-30 Pacific.

## Before timing a reusable comparison

Implement the grade and work rule, ordered
pivotal draws and vote correction in NumPy.
Test the public implementation against the
frozen probabilities and test inclusion and
estimation independently. Compare **all**
previously withheld families at 50k with
20k practice. That limit gave the largest
gain over uniform sampling in the stack
screen. This tests runtime on the same data.

* Measure the extra work after fitting and
  loading the solvers and earlier search
  records. Time allocating, sampling, pricing,
  searching each new policy separately, grading
  every proposed answer and estimating the
  scores. Use a fresh process per timed job,
  with the solver built, data in memory and
  the interpreter memo clear before search.
  Use a fixed CPU pool. Include worker creation
  and all IPC in the clock. Rotate execution
  order. No time discount for guesses that
  agreed with the archive.
* Target 20% under the learned rule. Compare
  ordered uniform at 20% and 22.5%. Increase
  uniform by 2.5 percentage points up to 35%
  if needed to cover median CPU **and** elapsed
  across seeds 0, 1 and 2. Sum all families
  before taking medians. At the first covering
  target report repeat variability, work, and
  the ratio of pooled exact paired variances.
  Compare to the next higher target too if
  available. Reconcile programs, attempts,
  execution counts and grades against the
  archives before interpreting results.
* Expect at least 20% lower paired variance
  at the covering target with gains in each
  family. Report the rule as an option for
  comparing new policies if it passes.
  This is a marginal evaluation cost with
  existing history. It does not include
  acquiring the data or making new models.
  The solve rate stays fixed. No tune, dev
  or test. Prefix `d28sf`. 2026-12-30 Pacific.

## Comparing new solvers costs less for the precision

![Measuring the cost of a new comparison](../reports/learning-value-20261221/cost-of-comparing-solvers.png)

**Use the [sampling rule](../docs/GUIDE.md#compare-solvers-with-a-partial-rerun)
for an initial comparison when relevant
search history exists.** The 20% learned
plan gave 29.41% less variance in paired
solve differences than uniform at 22.5%,
the first target covering both median costs.
CPU was 2.89% lower and elapsed was 2.43%
lower. In same-seed repeats the savings
ranged from 1.66% to 5.00% on CPU and
1.16% to 4.50% on elapsed.

| Relative to ordered uniform at | Paired variance | Pooling prices | Weighting lessons | Regularization | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| 20% | −38.91% | −29.62% | −28.20% | −77.99% | +9.00% | +9.45% |
| 22.5% | −29.41% | −19.46% | −15.81% | −74.86% | −2.89% | −2.43% |
| 25% | −19.92% | −8.07% | −5.31% | −71.31% | −11.04% | −10.79% |

* At the same request target the learned
  plan used 21.37% of attempts vs 20.09%,
  even though executions came close at
  19.94% vs 19.76%. Measure runtime before
  choosing a workload. Planning used 0.06%
  of the learned job's CPU. CPU and elapsed
  include starting workers, communication,
  sampling, pricing, fresh searches, grading
  and estimation. They exclude collecting
  histories, fitting candidates, loading and
  logging. The actual timing panel had mean
  absolute error 0.43 percentage points on
  pair differences vs 0.56 for uniform at
  22.5%. Use the exact variance above for
  comparing precision across possible draws.
* The exact pooled standard deviation fell
  from 0.699 to 0.587 percentage points.
  A small apparent improvement in solves
  still needs confirmation. The estimand
  is the difference on a fixed panel at a
  fixed 50k search limit. Using a selected
  winner as the next baseline on the same
  draw can introduce bias. Repeated comparisons
  also do not provide new source groups.
* The [public NumPy implementation](../experiments/search_evaluation.py)
  (`52226e10`) matched every frozen probability
  on both machines. All timed programs, grades,
  attempts and execution counts matched the
  stack archive. The first audit stopped at
  a missing digest import. Fixed it and audited
  the same jobs. No tune, dev or test.
* Registration `774e4da8`. See `d28sf-frozen.json`,
  `d28sf-results.json`, `launch/d28sfgrid.py`,
  `launch/d28sffix.py` and
  `launch/plot-cost-of-comparing-solvers.py`.
  2026-12-30 Pacific.
