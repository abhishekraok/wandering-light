# Can predictions teach a solver without learning a translation?

## Before matching requests by their forecasts

An unfamiliar policy can describe what
two tasks have in common without identifying
a single operation of the local language.
Try transferring **which problems are alike**.
Can we eliminate the [sequential credit assignment
across names](learning-to-use-a-foreign-policy.md#before-transferring-anonymous-advice-across-machines)
and summarize earlier problems with addition alone?

Use a [probability product kernel](https://www.jmlr.org/papers/volume5/jebara04a/jebara04a.pdf)
with a reference measure. Let p and r be two
forecasts by an external solver, and q its
smoothed prior. Compare them by

    K(p,r) = sum_i p_i r_i / q_i.

This scores sharing an unexpected preference
more strongly than sharing a common one.
A forecast equal to q has similarity one
to every request. Splitting a coordinate
in fixed proportions throughout p, r and q
does not change any similarity.

For each local action a accumulate the
earlier forecasts weighted by how often the
solver used a in its answer. Include one
initial vote q. Predict a multiplier for the
local probability of a by averaging K across
these votes. Normalize after multiplying
the existing local probabilities. The state
is one matrix and its column totals, independent
of stream length. Updates add outer products.
They can be combined in any order given
the same history of local answers.

* Use [the Python to stack streams](learning-to-use-a-foreign-policy.md#advice-from-python-helps-short-stack-searches)
  with shuffled requests, same anonymous
  forecasts, fixed solver, 10k and 100k
  attempts. No new tests or grades during
  learning. Count calls in the program the
  search actually submits. Verify agreement
  with direct summation, splitting coordinates,
  and reversing the order of a fixed history.
  This does not imply search is order independent.
* Compare the primary prior to a uniform q,
  the original online translation with uniform
  reference, and its fixed baseline. Isolate
  the effect of **rare** agreement by keeping
  the forecasts intact and using uniform q.
  To test whether learning the foreign policy
  matters, keep the sorted probabilities
  unchanged and assign ranks using shuffled
  training targets or permuted feature weights.
  Use uniform q for these controls and compare
  with the real uniform method. Also test
  weighting only by how often a local function
  occurred. Measure predictive lift on calls
  from the fixed solver with common history.
* Predict at least a point over fixed at
  10k, an advantage over the translation
  in either solves or wrong answers without
  losing solves, no loss on long requests
  or at 100k, at most 0.5 points more wrong
  than fixed, and no more executions. Use
  95% intervals pairing whole streams after
  averaging the two foreign policies. Require
  a positive lower bound over fixed to
  pursue transfer and an advantage against
  both matched controls to credit the learned
  rankings. For promising results check the
  reverse direction and the costs of learning.
  This comparison excludes fitting and update
  time. No tune, dev or test. Prefix `d28wl`,
  2026-12-30 Pacific.

## Before reversing transfer and comparing a sum with a mean

[Earlier Python search](learning-to-use-a-foreign-policy.md#counting-local-python-calls-beats-advice-from-the-stack)
benefited from local counts. Multiplying
the mean similarity by the same local count
gives the **sum** of those similarities,
including the initial unit. This removes
the division per action. A normalized
sum with uniform local costs predicts
actions by a kernel average, implementable
by the same ordering of matrix products as
[linear attention](https://proceedings.mlr.press/v119/katharopoulos20a.html).
A mean instead estimates how much
the *current* request resembles the history
of a given action, independent of how
much history it has.

* Before seeing the previous comparison,
  commit to this test on Python regardless
  of the result on the stack. Keep the old
  anonymous stack donor trained on ungraded
  submissions. Use the identical typed Python
  streams of distinct roots, at 256 attempted
  applications per request. Verify equal
  costs, counting and the old translation.
  Compare averaging and summing against each,
  using both the donor prior and uniform
  reference. Primary sums with the prior.
* Repeat with the original probabilities
  assigned by the ranks from shuffled labels
  or permuted axes. Compare with uniform
  reference on all three. Check direct
  summation, the application charge and
  every returned program. Compare predictive
  lift on equal-price paths and report solve
  and work with the learner's own updates.
* Seek 0.5 points over counting, a positive
  stream-paired 95% lower bound, a gain on
  long paths and no higher application use.
  Require an advantage over both scrambled
  rankings to credit training the donor.
  This test charges no time for the initial
  donor or online updates. No stack dev
  or test. Prefix `d28wm`, 2026-12-30 Pacific.

## Stronger prediction loses to counting on Python

![Transfer to Python by adding or averaging similarities](../reports/learning-value-20261221/weighing-python-solutions-by-stack-agreement.png)

**The strongest result came from the
shuffled control.** Summing agreement
relative to the donor prior gave 35.59%
solved. It gained 2.02 points [1.37, 2.77]
on equal prices but lost 0.27 [−0.21, 0.79]
to counting. Averaging with uniform reference
and ranks learned on shuffled targets
beat counting by 0.53 [0.16, 0.95].
This control was one of several comparisons.

| Weights for previous calls | Solved | 4+ | Budget used | Forecast lift |
|---|---:|---:|---:|---:|
| Equal prices | 33.56% | 1.58% | 73.11% | 0.00% |
| Count | 35.85% | 4.32% | 71.22% | 8.37% |
| Translate | 34.95% | 3.65% | 71.65% | 16.53% |
| Mean | 34.95% | 3.57% | 71.83% | 15.30% |
| Sum | 35.59% | 4.07% | 71.07% | 20.35% |
| Mean, uniform reference | 35.74% | 4.40% | 71.07% | 19.92% |
| Mean, shuffled targets | 36.38% | 4.90% | 71.05% | 6.05% |
| Mean, permuted axes | 35.53% | 4.40% | 71.13% | 11.50% |
| Sum, uniform reference | 35.37% | 5.07% | 71.51% | 0.23% |
| Sum, shuffled targets | 35.69% | 4.90% | 71.53% | −15.61% |
| Sum, permuted axes | 35.80% | 5.32% | 71.43% | −8.90% |

* The sum gained 0.64 points [0.10, 1.16]
  over the mean using the donor prior. With
  uniform reference the sum lost to both
  scrambled rankings. Lift compares geometric
  mean probability on fixed-solver calls to
  equal prices. It favored the sum using the
  prior. The best solve rate instead used a
  weak predictor. Each learner consumed its
  own answers during search.
* Checked actual application charges, previous
  controls, programs and updates using direct
  summation. The first run tried to hash a
  donor before writing it. Corrected before
  deployment. Paired intervals by stream,
  excluding donor and update costs.
  Registered in `3960a26c`, 2026-12-30 Pacific.

Under `checkpoints/learning-value-20261221/`
see `d28wm-frozen.json`, `d28wm-results.json`,
`launch/d28wmfix.py` and `launch/d28wmverify.py`.

## Before discarding the external forecasts

If every similarity equals c, the sum over
earlier calls with the initial vote becomes
1 + c n for n uses of a local function.
The mean becomes (1 + c n) / (1 + n).
A weak predictor can therefore give each
used action a bounded discount. Does the
first use of an action already tell us
most of what we need?

* Use the same Python streams and budgets.
  Commit to c = 4 for the primary mean.
  Compare c = 2 and 8, sums, ordinary
  counts and equal prices. Replace n by a
  single bit for ever used. At c = 4 the
  first vote gives 2.5, so use that same
  multiplier for every familiar function
  in the one-bit variant. Test also a
  shuffled mapping from recorded counts
  to affected actions, fixed throughout
  the stream. Seed 0 per block. Replay
  all prices from histories and exposures.
* Compare with the previous best scrambled
  forecast, with ties judged on the simpler
  rule. Predict the primary mean gains 0.4
  points over counting, with a positive
  paired 95% lower bound and at most 0.2
  points behind the previous best. Expect
  a gain on 4+ and no increase over counts
  in the share of the application budget
  used. Require a gain over shuffled
  assignment. Compare later requests to
  early ones within each stream. This
  diagnoses the earlier result on the same
  data. It cannot confirm a new best rate.
  If a simple rule passes, price the updates
  and repeat with a fresh order. No stack
  dev or test. Prefix `d28wn`, 2026-12-30 Pacific.

## Similar Python forecasts improve stack search

![Comparing agreement to translation and counting](../reports/learning-value-20261221/agreement-between-foreign-forecasts.png)

**On stack the solver learned from a policy
whose function names it could ignore.** At
100k the mean similarity relative to the
Python prior raised solves by 1.02 points
[0.34, 1.76] with 4.07% fewer executions.
At 4+ the gain was 0.63 [−0.45, 1.81].
Wrong answers rose 0.05 points [−0.47,
0.54]. At 10k the gain was only 0.73
[0.03, 1.50]. Wrong answers rose 0.54
points [0.11, 1.05]. This misses the short
search criteria. Measure the bill at 100k
before making an efficiency claim.

| Stack search | 10k | 100k | 4+ at 100k | Wrong at 100k | Executions at 100k |
|---|---:|---:|---:|---:|---:|
| Fixed | 60.20% | 69.80% | 51.83% | 18.36% | — |
| Translate with uniform reference | 60.45% | 70.60% | 51.33% | 18.66% | −7.35% |
| Mean using prior | **60.94%** | **70.82%** | **52.46%** | 18.41% | −4.07% |
| Mean using uniform reference | 60.81% | 70.65% | 51.54% | 18.63% | −7.41% |
| Uniform, shuffled targets | 59.86% | 69.63% | 51.83% | 18.31% | −10.51% |
| Uniform, permuted axes | 59.91% | 69.63% | 51.05% | 18.27% | −10.90% |
| Native probability times one plus local count | 57.92% | 67.27% | 47.47% | 18.17% | −14.25% |

* At 10k with uniform reference, learned
  ranks gained 0.95 points [0.20, 1.68]
  over shuffling targets and 0.90 [0.10,
  1.78] over permuting axes. At 100k these
  gains were 1.02 [−0.14, 2.24] and 1.02
  [0.15, 1.85]. The advantage of using the
  prior over translation is uncertain at
  both limits. Geometric prediction lift on
  fixed paths at 100k was 21.60% with the
  prior and 38.33% with translation.
* Checked every price against explicit sums,
  including splitting coordinates and reversing
  stored observations. The original comparison
  updated translation probabilities within a
  solution. Independent replay caught the
  discrepancy. Restored simultaneous updates
  and reran. All other methods reproduced
  every decision and the repaired translation
  matched the earlier study. Regraded after
  freezing. Averages over donors before
  pairing by stream. No dev, test or timing.
  Registered in `4bbd38d4`, 2026-12-30 Pacific.

Under `checkpoints/learning-value-20261221/`
see `d28wlscore.log` for the failed check,
`d28wlr-frozen.json`, `d28wlr-results.json`,
`launch/d28wlrgrid.py` and `launch/d28wlrscore.py`.

## Remembering only past use nearly matches counting on Python

**The first use matters but does not explain
the full gain from the scrambled forecast.**
The bounded discount reached 35.85% solved,
a tie with counting [−0.42, +0.37 points].
It spent 71.47% of the application allowance
versus 71.22%, and lost 0.53 points [0.21,
0.90] to the earlier scrambled forecast.
The difference from shuffling the actions
was 0.85 [0.00, 1.80]. Solves went from
35.60% to 36.10% between the early and
late portions of the streams, compared to
35.71% to 36.00% for counts.

| Method | Solved | 4+ | Budget used |
|---|---:|---:|---:|
| Equal prices | 33.56% | 1.58% | 73.11% |
| Count | 35.85% | 4.32% | 71.22% |
| Mean with c = 2 | 35.64% | 4.07% | 71.77% |
| Mean with c = 4 | 35.85% | 4.32% | 71.47% |
| Mean with c = 8 | 35.59% | 4.15% | 71.29% |
| Sum with c = 2 | 35.85% | 4.24% | 71.10% |
| Sum with c = 4 | 35.96% | 4.65% | 71.31% |
| Sum with c = 8 | 35.69% | 5.07% | 71.58% |
| One bit per action | 35.69% | 4.32% | 71.60% |
| Shuffled assignment | 35.00% | 2.91% | 72.18% |

One bit per action gained 2.13 points
[1.39, 2.88] on equal prices. No rule passed.
Recomputed ranks, prices and calls from
histories and verified returned programs.
The earlier scrambled result is reused only
for solves and work. Registration `c9f3005d`,
2026-12-30 Pacific. See `d28wn-frozen.json`,
`d28wn-results.json`, `launch/d28wngrid.py`
and `launch/d28wnscore.py` in the same directory.

## Before paying for forecast agreement

* At 100k on the same shuffled stack streams,
  compare fixed search to mean agreement using
  the Python prior. Reproduce the programs,
  decisions, work and grades with separate
  fresh processes. Include startup, features,
  online updates, input loading, search,
  grading and output. Use warm native builds
  and rotate the order of fixed and both
  donors. Average donor costs within each
  rotation before taking medians.
* Distinguish receiving a trained policy,
  fitting from a previous log, and also
  charging for the Python search that
  produced that log. Time the fit anew,
  checking exact agreement. Add the archived
  source-search cost separately. It is a
  historical comparison on the same machine.
* Predict a gain at 100k if a forecast is
  available and a loss if acquiring the log.
  Compare both CPU and elapsed to fixed 100k,
  then 125k, 175k, 250k, doubling thereafter,
  stopping at the first limit covering both
  clocks for each bill. Freeze these margins
  before grading the alternative limits.
  To recommend an option require a positive
  lower 95% bound over the covering fixed
  solver with no loss on 4+ and no more than
  0.5 points more wrong. Compare times by
  rotation and flag narrow differences.
  No dev or test. Prefix `d28wo`,
  2026-12-30 Pacific.

## Before learning from surprising calls in similar solutions

A solver already trained on its own
language may be able to use its own forecasts
instead of needing a foreign one. The
[previous update](learning-names-from-its-own-solutions.md)
counted what earlier solutions used and a
[recent-memory comparison](learning-from-errors-in-call-forecasts.md#short-memory-helps-on-repeats-and-loses-the-effect-after-shuffling)
motivates asking which solutions should count.
Giving extra weight to an action that the
policy already expected can reinforce the
very bias that led the search to it.

* Keep the stronger 175k combined learner
  with its own learned functions, 100k verified
  practice, stopping rule, early joins,
  extra questions and compiled loops. Keep
  early completion off. Use the shuffled
  streams from the previous stack study as
  primary. Also check the related requests
  together, using the same excluded sources
  and fits. All updates use the solver's
  own submitted paths without grades.
* Each request has an original probability
  vector p over the local vocabulary before
  adaptation. Use it as the forecast. Use
  the model prior as reference. On the
  next question compute similarities K to
  previous forecasts r. If a submission used
  action a a total of y_a times, over m
  priced calls, update expected use by m r_a.
  Multiply the original probability of a
  by the ratio

      (1 + sum K y_a) / (1 + sum K m r_a).

  Normalize before rounding. Evaluate K at
  each question including subquestions. Learn
  once per submission, using its original
  request forecast. Input reads and unknown
  actions contribute no observations.
* Compare frozen, K = 1, the earlier mean
  similarity with actual counts in the
  denominator, and a control renormalizing
  the similarities to average one over past
  calls. For a null, randomly permute the
  observed solutions and their expected counts
  together among previous forecasts before
  weighting (seed 0, only observations with
  priced calls). This preserves the set of
  similarities. Compare to a uniform reference
  and include a second forecast from each
  Python donor using the same expectation
  correction. Verify by direct summation
  of the history and compare to earlier
  frozen and unweighted submissions.
* Predict a gain of at least 0.5 points over
  frozen on shuffled streams, at most 0.2
  more points wrong, no loss on longer
  requests, no increase over 2% in executions,
  and an advantage against uniform weighting
  and shuffling. Measure geometric mean probability on
  actions from frozen histories too.
  Compare by whole streams. Before timing,
  repeat a qualifying gain on the same
  training tune requests under different
  fits. No dev or locked test. Prefix
  `d28wp`, 2026-12-30 Pacific.

## The transfer advantage narrows when fixed search gets the time back

![Charging for transferred forecasts](../reports/learning-value-20261221/paying-for-forecast-agreement.png)

**At equal attempts the gain held. At
the first fixed limit covering both clocks
it shrank to 0.49 points [−0.10, 1.16].**
This was 70.82% against 70.34% with
52.46% against 52.39% on 4+ and 18.41%
against 18.56% wrong. No promotion.

| What the 100k learner pays for | CPU vs fixed 100k | Elapsed vs fixed 100k | Covering fixed limit | CPU vs cover | Elapsed vs cover | Fixed solves |
|---|---:|---:|---:|---:|---:|---:|
| Using a trained donor | +1.38% | +2.87% | 125k | −10.28% | −9.41% | 70.34% |
| Also fitting from a log | +2.22% | +7.86% | 125k | −9.54% | −5.01% | 70.34% |
| Also searching in Python | +76.34% | +66.01% | 500k | −31.61% | −33.97% | 73.06% |

* With the donor ready, time against fixed
  100k changed sign with run order. Relative
  CPU ranged from −5.22% to +1.38% and
  elapsed from −2.11% to +2.87%. At 125k
  every rotation covered both clocks even
  with fitting. The gap between rungs leaves
  substantial time unused.
* The Python search bill comes from earlier
  runs. Against fixed 250k, charging it cost
  6.12% more CPU and 0.69% less elapsed.
  Fixed 250k already solved 71.75%. At
  500k the learner lost 2.24 points
  [1.46, 2.95]. A transfer study makes
  sense when the source policy has other uses.
* Refit from ungraded solutions, reproduced
  every coefficient, price and submission at
  100k, checked identical results across
  rotations at every limit and independently
  regraded. The timed processes included
  grading after submission. The choice of
  comparison used only time. Intervals by
  shuffled stream. No dev or test.
  Registration `d1dc23ff`, 2026-12-30 Pacific.

See `d28wo-frozen.json`, `d28wo-results.json`
and `launch/d28wo{fit,cell,grid,score}.py`
under `checkpoints/learning-value-20261221/`.

## Before holding fixed search to its original allowance

* Make mean agreement a small optional
  streaming update in
  [search_prices](../experiments/search_prices.py).
  Check the 100k programs, prices, work and
  grades against the previous implementation.
  One trained donor is used at a time. No
  target grades during learning. Leave the
  ordinary solver alone.
* On the same shuffled stack training
  exclusions compare to fresh fixed 100k.
  Allow the learner 100k, 90k and 80k.
  Pick the largest limit fitting **both**
  median CPU and elapsed with a pretrained
  donor before reading scores. Separately
  charge for fitting from existing logs.
  Repeat with warm builds in rotated order,
  averaging donors within each rotation.
  Report changes by order. Use independent
  fresh processes for each search and fit.
* Predict that 90k with a donor ready
  fits, gains at least 0.5 points with
  a positive lower 95% bound by stream,
  holds 4+ solves and adds at most
  0.5 points wrong. Use the same criteria
  with fitting as a secondary comparison.
  This checks a fixed resource cap, on the
  same questions used to discover the method.
  Require a repeat on different requests
  before claiming transfer generalizes.
  No dev or locked test. Prefix `d28wq`,
  2026-12-30 Pacific.

## The trained solver benefits mainly on nearby related requests

![Online updates on shuffled and related requests](../reports/learning-value-20261221/learning-from-related-requests.png)

**The primary test failed.** Using a
trained local policy to predict what calls
to expect in similar solutions lost 0.10
points [−0.63, +0.54] on shuffled streams.
The change was −0.10 [−0.51, +0.28]
against ignoring similarity and −0.05
[−0.48, +0.36] against permuting it.
The simpler mean similarity divided
by actual past use gained 0.15 [−0.29,
+0.61] over frozen and lost 0.28 points
on 4+. Keep the trained policy frozen.

| 175k solver on shuffled streams | Solved | 4+ | Wrong | Executions vs frozen | Predictive lift |
|---|---:|---:|---:|---:|---:|
| Frozen | 77.20% | 64.61% | 18.27% | — | — |
| Expected use without similarity | 77.20% | 63.48% | 18.17% | −0.15% | −1.55% |
| Expected use on similar requests | 77.11% | 63.62% | 18.36% | +0.59% | −3.14% |
| Mean similarity using actual use | 77.35% | 64.33% | 18.02% | +1.82% | −0.70% |
| Rescaled similarities | 77.11% | 63.48% | 18.41% | +1.02% | −2.70% |
| Permuted similarities | 77.16% | 63.48% | 18.17% | −0.43% | −4.89% |
| Uniform reference | 76.38% | 62.64% | 18.90% | +3.45% | −16.99% |
| First Python policy | 77.11% | 63.20% | 18.46% | +0.96% | −5.29% |
| Second Python policy | 76.96% | 63.20% | 18.41% | +0.29% | −5.29% |

* The secondary order keeps questions from
  the same source together. Here the simpler
  rule raised solves from 77.20% to 78.03%
  [+0.33, +1.32 points] and reduced wrong
  submissions from 18.27% to 17.39%
  [−1.51, −0.30 points]. Executions rose
  0.80%. The effect was +0.27 points
  [−0.27, +0.81] on a source's first
  request and +2.24 [+1.14, +3.61] on later
  ones. The comparison with unweighted
  expected use was +0.54 [−0.15, +1.22].
  This exploratory result resembles the
  [earlier short memory effect](learning-from-errors-in-call-forecasts.md#short-memory-helps-on-repeats-and-loses-the-effect-after-shuffling).
* Predictive lift measures the change in
  geometric mean probability assigned to
  calls on the frozen solver's paths, using
  frozen submissions for history too. On
  the secondary order mean similarity lost
  0.37% overall but gained 10.80% on later
  requests. This suggests testing whether
  identical inputs account for reuse.
* Verified prices on all requests and
  subquestions by directly summing over
  earlier paths. Checked the previous frozen
  and unweighted paths and regraded the
  programs. Paired by whole stream. No
  timing, dev or test. Registration
  `98f20700`, 2026-12-30 Pacific.

See `d28wp-frozen.json`, `d28wp-results.json`,
`launch/d28wpgrid.py` and `launch/d28wpscore.py`
under `checkpoints/learning-value-20261221/`.

## Before separating a shared problem from mere proximity

The original stream groups requests by
source, and its construction also tends to
pack larger groups first. To tell an order
effect from remembering related solutions,
hold fixed which member of each group
comes first and intervene on the history
available to a request.

* Use the 175k trained solver above. On
  shuffled requests compare the simpler
  mean similarity to keeping **only** the
  earlier submissions with identical
  visible inputs or **only** those with
  different inputs. Index by the full ordered
  input table of the top-level question,
  including for the costs of subquestions.
  No source identity or grades enter the
  learner. Predict that same-input history
  will gain at least 0.5 points over frozen
  with a positive lower 95% bound paired
  by stream, no loss at 4+, at most
  0.2 points more wrong and at most 2%
  extra executions. Require a gain over
  using all and over different-input
  history to consider timing.
* Also shuffle **groups** of identical
  inputs within a stream, preserving each
  group's internal order from the original
  stream. Reproduce the original and
  shuffled outcomes with all history.
  Compare all, same and different on the
  original stream, and all and same with
  reshuffled groups. Same-input submissions
  should be identical under rearranging
  groups. Use the public memory for all
  and same. Check every price against
  direct sums. Separate first and later
  visits by inputs. No dev or test. Prefix
  `d28wr`, 2026-12-30 Pacific.

## A ready donor improves the overall score at the original time budget

![Transfer under a fixed time budget](../reports/learning-value-20261221/forecast-transfer-under-a-fixed-budget.png)

**Starting from fixed stack costs, a ready
Python policy gained 0.71 points [0.05,
1.45] with 6.29% less CPU and 3.80% less
elapsed.** The improvement is on the training
exclusions used to discover the method.
It missed the criterion on longer tasks,
−0.07 points [−1.17, +1.15]. Overall wrong
answers rose 0.10 points [−0.35, +0.53].
Keep [ForecastMemory](../experiments/search_prices.py)
available for experiments. No change to
the trained solver or dev result.

| Limit | Solved | 4+ | Wrong | Ready CPU | Ready elapsed | Refit CPU | Refit elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed 100k | 69.80% | 51.83% | 18.36% | — | — | — | — |
| Transfer 100k | 70.82% | 52.46% | 18.41% | −1.15% | +0.77% | −0.36% | +5.65% |
| Transfer 90k | 70.51% | 51.76% | 18.46% | −6.29% | −3.80% | −5.50% | +1.09% |
| Transfer 80k | 70.09% | 51.12% | 18.51% | −12.10% | −9.26% | −11.31% | −4.37% |

* Warm builds and fresh processes. At
  90k with the donor ready, CPU fell
  4.47% to 6.29% across rotations.
  Elapsed fell 0.89% to 5.58%. Executions
  fell 10.11%. The donors individually
  gained 0.58 [−0.14, +1.36] and 0.83
  [0.05, 1.71] points. The primary estimate
  averages their outcomes before pairing
  by stream. Running either donor once
  costs the reported average in expectation.
* With fitting from a log, 90k missed
  median elapsed even though it fit in
  one order. At 80k the gain was 0.29
  [−0.44, +1.13] with 0.70 points fewer
  longer solves. CPU fell 7.54% to 11.31%
  and elapsed 1.50% to 6.15% by rotation.
  Neither comparison pays for the
  [source search](#the-transfer-advantage-narrows-when-fixed-search-gets-the-time-back).
* The public code in `3c4fbba1` reproduced
  all 100k prices, programs, work and grades.
  Verified every price from direct sums,
  every grade by replay and both budget
  choices from the clocks. Decisions were
  identical across rotations. No dev or test.
  Registration `3068093d`, 2026-12-30 Pacific.

See `d28wq-frozen.json`, `d28wq-results.json`,
`launch/d28wofit.py`, `launch/d28wqcell.py`,
`launch/d28wqgrid.py` and `launch/d28wqscore.py`
under `checkpoints/learning-value-20261221/`.

## Shared inputs explain only part of the gain

![Identical and different input histories](../reports/learning-value-20261221/shared-inputs-and-forecast-agreement.png)

**Remembering identical inputs alone gained
0.19 points [−0.05, +0.51] on shuffled
requests.** That saved 2.13% of executions
and kept 4+ at 64.61% with 18.22% wrong
versus 18.27%. The gain over all history
was 0.05 [−0.42, +0.49] and over other
inputs 0.05 [−0.39, +0.44]. Below the
criterion for timing.

| Earlier solutions available | Original | Regrouped | Shuffled | Shuffled first | Shuffled later | Shuffled 4+ |
|---|---:|---:|---:|---:|---:|---:|
| None | 77.20% | 77.20% | 77.20% | 78.48% | 73.25% | 64.61% |
| All | 78.03% | 77.59% | 77.35% | 78.54% | 73.65% | 64.33% |
| Same inputs | 77.55% | 77.55% | 77.40% | 78.48% | 74.05% | 64.61% |
| Different inputs | 77.69% | — | 77.35% | 78.54% | 73.65% | 64.33% |

* Earlier work had identical visible
  inputs for 24.40% of requests. On the
  original order the gain over frozen
  was 0.34 points [0.10, 0.63] using
  only that history and 0.49 [0.05, 0.93]
  excluding it. Other inputs can still
  be from related sources. The contrast
  measures the value of the input table,
  without establishing transfer to new tasks.
* Reordering input groups preserved every
  same-input submission, as required. The
  gain with all history was 0.39 [−0.10,
  +0.88] in this order. Reproduced every
  original and shuffled all-history decision
  with the public update, verified costs
  directly and regraded. No timings, dev
  or test. Registration `dfbdc3e7`,
  2026-12-30 Pacific.

See `d28wr-frozen.json`, `d28wr-results.json`,
`launch/d28wrgrid.py` and `launch/d28wrscore.py`
under `checkpoints/learning-value-20261221/`.

## Before removing the association with particular earlier solutions

The [fixed-budget result](#a-ready-donor-improves-the-overall-score-at-the-original-time-budget)
leaves an alternative to transferring
which problems are alike. If the donor
produces high similarity to earlier requests
in general, *any* action seen before gets
a discount. Can that explain the gain?

* Keep the Python donor forecasts, their
  prior, and the shuffled training streams.
  Use 90k for every method. Include fresh
  fixed 90k, the earlier fixed 100k and
  reproduce full transfer. Average donor
  results before pairing by stream.
* Permute similarities among the earlier
  submitted solutions with priced actions
  (seed zero, updated on each request).
  Separately replace each similarity by
  their mean. This is the expected multiplier
  under permutation before normalization.
  Finally divide all similarities by that
  mean, preserving relative association
  while removing the global scale. Use
  each solver's own ungraded submissions.
  Verify with direct sums.
* Expect the full rule to beat both the
  shuffled and averaged controls by at least
  0.5 points with positive lower 95% bounds.
  Otherwise withhold credit for matching
  particular previous questions. A new
  method would need at least a 0.5 point
  gain over fixed 100k, a positive lower
  bound, no lost 4+ solves or extra calls
  and at most 0.5 points more wrong for
  fresh timing. No dev or test.
  Prefix `d28ws`, 2026-12-30 Pacific.

## The link to a particular solution carries information

![Transfer with the connection between forecasts and solutions removed](../reports/learning-value-20261221/which-earlier-solution-matters.png)

**At 90k, matching a forecast to its own
solution gained 0.97 points [0.12, 1.89]
over replacing similarities by their mean,
and 1.97 [1.15, 2.79] over reassigning
them at random.** Both contrasts passed.
The mean preserves a shared discount or
penalty for familiar actions. This alone
does not explain transfer.

| Stack search | Solved | 4+ | Wrong | Executions vs fixed 100k |
|---|---:|---:|---:|---:|
| Fixed 100k | 69.80% | 51.83% | 18.36% | — |
| Fixed 90k | 69.46% | 50.98% | 18.36% | −6.22% |
| Full 90k | 70.51% | 51.76% | 18.46% | −10.11% |
| Replace by mean | 69.53% | 50.98% | 18.24% | −7.94% |
| Permute | 68.53% | 49.86% | 18.70% | −4.64% |
| Divide by mean | 70.00% | 51.47% | 18.92% | −7.50% |

* The gain over fixed 90k was 1.05 points
  [0.24, 1.92]. The full rule gained 0.51
  [0.00, 1.12] against dividing by the mean.
  At 4+ it gained 0.77 [−0.49, +2.16]
  over replacing by the mean and 1.90
  [0.52, 3.37] over permutation. Permutation
  can actively hurt, so the contrast with
  the mean is the more informative one.
* Verified the earlier transfer choices,
  direct sums, work and grades. Every
  update uses the method's own history.
  Only full transfer and fixed 100k have
  [matched timings](#a-ready-donor-improves-the-overall-score-at-the-original-time-budget).
  No other method qualified. Same training
  requests. No dev or test. Registration
  `cb6caca7`, 2026-12-30 Pacific.

See `d28ws-frozen.json`, `d28ws-results.json`,
`launch/d28wsgrid.py` and `launch/d28wsscore.py`
under `checkpoints/learning-value-20261221/`.

## Before allowing only one request per source

* Keep only the first request of each
  generating source in each shuffled stream.
  No other requests from that source enter
  learning or scoring. Verify source
  disjointness across streams and report
  any repeated visible inputs. This changes
  the request mix and history length. It
  tests whether repeated sources are needed
  on these training exclusions.
* Repeat the 90k Python transfer comparison
  with the same donors, mean and permutation
  controls and fixed prices at 90k and 100k.
  Use ungraded submissions for updates.
  Verify charges and grades independently.
  Predict positive gains over both controls,
  both fixed baselines and no loss on 4+
  against fixed 90k. Require positive lower
  bounds by stream vs the mean and fixed 100k
  before calling the gain clear. Separate
  this diagnostic from matched timing and
  generalization to independent data.
  No dev or test. Prefix `d28wt`,
  2026-12-30 Pacific.

## Removing repeated sources preserves the estimate with wider uncertainty

![One request from each generating source](../reports/learning-value-20261221/forecast-agreement-on-distinct-sources.png)

**On streams with no repeated source,
90k transfer gained 1.15 points [0.10,
2.21] over fixed 90k and 0.68 [−0.16,
+1.61] over fixed 100k.** The original
estimate against 100k was 0.71 points.
The diagnostic misses its required lower
bounds. It supports testing on independent
requests.

| Method | Solved | 4+ | Wrong | Executions vs fixed 100k |
|---|---:|---:|---:|---:|
| Fixed 100k | 69.84% | 50.10% | 17.12% | — |
| Fixed 90k | 69.36% | 48.89% | 17.26% | −6.34% |
| Full 90k | 70.52% | 50.10% | 17.09% | −9.18% |
| Mean 90k | 69.43% | 49.09% | 17.19% | −7.57% |
| Permute 90k | 68.51% | 48.59% | 17.32% | −4.06% |

* Transfer gained 1.09 points [0.00,
  2.13] over the mean and 2.00 [1.01,
  2.88] over permutation. At 4+ it
  gained 1.21 [−0.24, +2.77] over
  fixed 90k and tied fixed 100k.
* Sources never repeat. Earlier identical
  inputs occurred for 0.00% within a
  stream, 0.27% pooling streams. The
  learner resets between streams.
  Rebuilt the selection and prices,
  replayed the programs, checked fixed
  90k against the full workload and
  regraded the fixed 100k reference.
  Paired by stream. No new timings,
  dev or test. Registration `0ba7927d`,
  2026-12-30 Pacific.

See `d28wt-frozen.json`, `d28wt-results.json`,
`launch/d28wtgrid.py` and `launch/d28wtscore.py`
under `checkpoints/learning-value-20261221/`.

## Before replacing the donor with signed features

Could a solver learn from search just
by storing the features of the questions
each action helped solve? Keep the
same mean-agreement update. Replace
the Python forecast by a distribution
over **feature and sign**.

* Use the full 90k shuffled streams.
  Center each coordinate of the shared
  relation features using previous
  requests and divide by its running
  standard deviation floored at 0.25.
  Put the positive and negative parts
  in separate coordinates and normalize
  by total absolute value. The reference
  and the no-information prediction are
  uniform. Start with zero residuals.
  Each forecast stays fixed once made.
* Compare using the raw features directly,
  omitting the scale division, permuting
  the history at each step and averaging
  the similarities. Use the earlier
  fixed 90k, 100k and full 90k Python
  forecasts as references.
* Expect a gain over the mean and
  permuted controls but a loss against
  full Python transfer. Require at
  least 0.5 points over fixed 100k
  with a positive lower bound by
  stream, no loss at 4+, at most
  0.5 more points wrong and no extra
  executions for timing. No dev or test.
  Prefix `d28wu`, 2026-12-30 Pacific.

## The learned forecast beats signed relation features

![Sharing features and forecasts across earlier solutions](../reports/learning-value-20261221/sharing-features-or-forecasts.png)

**The Python policy gained 0.51 points
[0.03, 1.05] over standardizing local
features in the same update.** At 90k,
standardized features gained 0.54 points
[−0.19, +1.27] against fixed 90k and
0.19 [−0.39, +0.74] against fixed 100k.
Against 100k the 4+ change was −0.28
[−1.44, +0.77]. No new timing.

| Input to memory | Solved | 4+ | Wrong | Executions vs fixed 100k |
|---|---:|---:|---:|---:|
| Fixed 100k | 69.80% | 51.83% | 18.36% | — |
| Fixed 90k | 69.46% | 50.98% | 18.36% | −6.22% |
| Python forecast | 70.51% | 51.76% | 18.46% | −10.11% |
| Standardized features | 70.00% | 51.54% | 18.66% | −10.40% |
| Center only | 69.85% | 51.12% | 18.51% | −11.51% |
| Raw features | 68.83% | 49.44% | 18.02% | −18.75% |
| Standardized, mean similarity | 69.51% | 50.98% | 18.36% | −6.78% |
| Standardized, permuted similarity | 69.12% | 50.14% | 18.41% | −4.90% |

* Standardizing gained 1.17 points [0.19,
  2.18] over raw features, 0.15 [−0.37,
  +0.63] over centering alone and 0.88
  [0.14, 1.64] over permuted scores. The
  advantage over the mean was 0.49
  [−0.27, +1.26]. Most of the apparent
  improvement over raw features is already
  present with centering.
* Rebuilt each prediction from previous
  features, checked charges by summing
  over preceding calls and regraded the
  outputs and earlier references. The
  prior Python policy was fitted on its
  own search results. This comparison
  charges neither fit nor deployment time.
  Paired intervals by stream. Same training
  exclusions, no dev or test. Registration
  `1fc67298`, 2026-12-30 Pacific.

See `d28wu-frozen.json`, `d28wu-results.json`,
`launch/d28wugrid.py` and `launch/d28wuscore.py`
under `checkpoints/learning-value-20261221/`.

## Future work

**Test whether similarity learned in one
language transfers to a new workload cheaply
enough to beat learning directly from that
workload.** Use the
[public memory](../experiments/search_prices.py)
with the [existing deployment recipe](../docs/GUIDE.md#learn-when-to-accept-an-early-answer)
as the local alternative.

1. Freeze the donor, its input scaling,
   and the 90k rule. Use a fresh set of
   task-generating programs disjoint from
   the streams in this record. Generate
   from training material only. Begin with
   one request per source. Keep repeated
   requests separate. Reordering the same
   tasks cannot answer the generalization
   question.
2. Compare to fixed 100k, a local policy
   given the same whole-job budget, and
   replacing similarity by the running
   mean on the same stream. Use
   standardized features for the lightweight
   local comparison. Charge donor fitting
   and source search separately when the
   policy is unavailable. Time scripts in
   new processes with both clocks and
   freeze affordable limits before grading.
3. If useful, try *learning which earlier
   search changes the next decision*. As
   a training label, draw a request before
   seeing its outcome. Run it with and
   without one randomly chosen earlier
   submission, fixing all other history
   and its search budget. Predict the change in
   correct solves, mistakes and execution
   cost on unseen sources. Compare against
   forecast agreement, predicting future
   calls and ignoring the submission. Count
   the cost of producing the labels.
   A better predictor of search's existing
   decisions can still make it solve less.

The runnable example is in the
[guide](../docs/GUIDE.md#use-forecast-memory).
For the timed comparison start from
`launch/d28wqgrid.py` and `launch/d28wqscore.py`.
The first-per-source variant starts at
`launch/d28wtgrid.py`. Keep new results
under a fresh prefix, with comparisons
registered before running. These drivers
are local to the experiment archive.
Leave the locked test closed.
