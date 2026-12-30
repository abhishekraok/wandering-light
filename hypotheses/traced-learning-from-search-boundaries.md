# Which competing computations determine the cost of discovery?

## Before measuring a change in search cost

Consider a solver that tries programs in order
of total price. A slight price change may move a
program from just before the answer to just after
it. Much cheaper programs still have to run.
Which operations should become more expensive
if we want to make a discovery sooner?

* [Counting all expression trees](traced-pricing-search-volume.md)
  ignores which values actually survive pruning.
  [Counting the final calls](traced-learning-from-attempts.md)
  ignores the price paid to compute the operands.
  [Ranking against samples](traced-learning-progress.md)
  spent the gradient on many proposals well
  ahead of the solution. Instead, trace **each
  attempt back through its arguments**, including
  repeated uses. Add a unit of credit to each
  operand of each attempted call, then propagate
  their totals in reverse order over the stored
  expressions. Each recorded expression needs to
  distribute its total only once. Check this
  against reconstructing every proposed tree.
* Suppose the number of proposals before price C
  is smooth on a small price interval. For a
  price change d, the answer moves by its sum of
  d over operations. The proposals near the
  boundary move on average by their own sum.
  The difference times the local slope of log
  proposals with respect to C approximates the
  change in log work. This is a heuristic with
  rounded prices, ties, changed intermediate
  states and possible changes of answer.
* Use the [archived forward solver](traced-choosing-arguments.md#easier-questions-help-more-after-a-short-search-misses)
  on excluded training sources with its 20k
  learner. Require a shown fit after at least
  100 attempts at a limit of 50k. That covers
  45.98% of requests before changing prices.
  No hidden grades. Reproduce baseline decisions
  and attempts with the recorder enabled.
  Forecast which of two equal and opposite price
  changes finds a fit sooner. For each action
  inside the allowed range, independently add or
  subtract one, keeping reads and prices at 3
  or 24 fixed. Use paired signs with seeds 0,
  1, 2, 3. Primary leaves every action in the
  known program unchanged, so predicting just its
  own cost cannot help. Also vary all eligible
  prices. Permit 200k for each new search and
  treat an unfinished search as censored there.
* Compare the average over the final three
  price levels, the last level, the full prefix,
  and the root operation alone. Do not include
  unvisited ties. Also predict using the earlier
  untyped volume model, the action probabilities,
  the price change of the answer alone and a
  constant. For probabilities use the expected
  change per unit price times the answer price.
  For signed choices any positive slope suffices.
  Report direction accuracy with half credit on
  forecast ties, ignoring equal actual work and
  reporting their share. Pair by source. Also
  check the subset retaining exactly the original
  program under both changes.
* Expect the three-level average to exceed 60%
  accuracy and beat the untyped volume estimate
  and root counts by at least two points under
  protected answers. Require a positive paired
  95% lower bound over each to advance it. Advance
  the full prefix or last level instead if it
  meets the same requirements, preferring the
  full prefix. If a rule passes, test whether
  using it to update a policy actually buys
  solutions. Charge every search and the recording
  and fitting costs before claiming a gain.
  No dev or locked test. Prefix `d28qt` under
  `checkpoints/learning-value-20261221/` in
  the main checkout. 2026-12-30 Pacific.

## Tracing competing programs predicts the cheaper search

![Choosing the cheaper price change by following competing calls](../reports/learning-value-20261221/credit-for-competing-computations.png)

**Count the work inside the operands.** With
every price in the original answer held fixed,
the whole history predicted the cheaper direction
86.17% of the time. That beats the untyped volume
estimate by 5.05 points [3.86, 6.25] and counting
only final operations by 8.41 [7.20, 9.62].
The predicted direction was accurate in 85.43%
to 86.68% across perturbation seeds.

| Estimate | Fixed answer price | Same fit | All eligible prices | Same fit |
|---|---:|---:|---:|---:|
| Change in answer price alone | 50.00% | 50.00% | 83.12% | 83.16% |
| Action probabilities | 79.74% | 84.71% | 90.69% | 93.81% |
| Untyped tree count | 81.12% | 86.09% | 91.20% | 94.39% |
| Last operation, full history | 77.76% | 82.15% | 90.49% | 93.12% |
| Entire programs, last price | 78.16% | 81.81% | 89.22% | 91.29% |
| Entire programs, last three prices | 85.26% | 90.65% | 93.18% | 96.11% |
| Entire programs, full history | **86.17%** | **91.60%** | **93.56%** | **96.45%** |

* The registered three-level forecast also passed,
  gaining 4.14 points [2.84, 5.45] over volume.
  The full history was simpler and slightly more
  accurate. The last price alone contained 17.03%
  of attempts on average. The last three contained
  60.65%. There is no evidence here that giving
  extra weight to the boundary helps.
* Same fit keeps the cases where both perturbed
  searches return exactly the original program,
  78.76% and 73.25% respectively. Equal effort
  excluded 0.13% in each condition. Neither side
  ran out of attempts with answer prices fixed.
  With all eligible prices changed, 0.03% of
  pairs had an unfinished search, charged the
  full allowance. The prediction used the direction
  of the change. Its magnitude need not be accurate.
* Replayed every baseline decision and checked
  reverse accumulation against an explicit recursive
  count on every attempted tree, including invalid
  executions. Coefficients times prices recovered
  the exact sum of proposal charges. This experiment
  measures direction given an earlier successful
  search. No solve, timing or hidden-grade claim.
* Registered in `ef423d0f`. See `d28qt-frozen.json`,
  `d28qt-interventions.json`, `d28qt-results.json`,
  `launch/d28qtprobe.py`, `launch/d28qtgrid.py`,
  `launch/d28qtapply.py`, `launch/d28qtscore.py`
  and `launch/plot-credit-for-competing-computations.py`.
  2026-12-30 Pacific.

## Before learning from the competitors alone

Let **a** count actions in the solution, **b**
their average counts per competing program and
**p** the action probabilities before rounding.
Leave the fixed-price reads out of all three.
For logits giving prices −2 log p, a direction
that reduces the forecast cost, up to scale, is

    a − sum(a) p − (b − sum(b) p).

The first terms are the usual supervised update.
The remaining correction does **not require the
answer**. When an operation is used more in
competing programs than the probabilities suggest,
it should be more expensive. The correction could
still hurt. A successful operation may help so
often precisely because it is tried a lot.

* Freeze the same verified 20k learner separately
  for each training complement. Run it forward for
  up to 4096 attempts per earlier practice request.
  Stop on the first visible fit. Count cumulative
  competitors including the final call, whether
  the search ends with a program or without one.
  Use no new grades. Use the full history from the
  preceding experiment. Check counts and decisions
  against ordinary execution and recursive totals.
* Apply one step to the existing logit fit. Use its
  standardized inputs with an intercept, charging
  the same ridge cost of 16. Use the existing
  [preconditioner](../experiments/price_fit.py)
  with the original prior and competitor masses.
  Ignore rounding and clipping for this step.
  Normalize by the root mean squared price change
  under the old probabilities on practice, centering
  each change by the old probability mean. Primary
  step has scale 0.5 in price units. Also try
  0.25, 1 and reversing the primary direction.
* At 0.5 compare using only the final operation of
  each attempt, shuffling corrections between
  requests, a global intercept alone, and increasing
  confidence in the incumbent logits. All see the
  same learner and priced vocabulary. Check how
  often prices actually move and separate the
  effects on earlier work and on new requests.
* Freeze submissions at 10k and 50k on excluded
  sources under forward search. Reproduce the
  ordinary decisions before interpreting any
  change. Regrade and pair by generating source.
  I expect faster discovery on shared successes.
  Try the full solver at a scale gaining at least
  0.50 points overall and improving 4+ at one
  budget with no more than 0.25 points lost at
  the other, or saving 10% of attempts on shared
  successes with no solve loss at either. Include
  simpler qualifying controls and check whether
  full credit helps over them. Charge training
  and both clocks before any cost claim. No
  dev or test. Prefix `d28qu`. 2026-12-30 Pacific.

## Prices learned from competing programs help forward search

![Predicting prices from every search attempt](../reports/learning-value-20261221/learning-the-price-of-competition.png)

**Try the stronger solver.** The largest step gained
0.83 points [0.19, 1.49] at 10k and 1.40 [0.28,
2.62] at 4+. At 50k the estimates were 0.49
[−0.14, 1.11] and 1.12 [−0.14, 2.43]. The
primary 0.5 step gained 0.44 overall at both
limits and missed the screen. Counting only
last calls at scale 0.5 gained 0.73 [0.19, 1.29]
at 10k. The difference between this and the
larger full update was 0.10 [−0.48, 0.67].
There is no clear advantage for tracing operands
in the **learned update** yet.

| Change | 10k | 4+ | 50k | 4+ | Wrong at 50k | Shared work at 50k |
|---|---:|---:|---:|---:|---:|---:|
| None | 63.47% | 42.42% | 69.02% | 50.28% | 13.01% | 100.00% |
| Step 0.25 | 63.76% | 42.98% | 69.12% | 50.14% | 13.05% | 93.00% |
| Step 0.5 | 63.91% | 43.26% | 69.46% | 51.26% | 13.30% | 90.71% |
| Step 1 | **64.30%** | **43.82%** | **69.51%** | **51.40%** | 13.25% | **90.40%** |
| Reverse | 63.08% | 41.85% | 68.63% | 49.30% | 12.96% | 112.13% |
| Last calls | 64.20% | 43.40% | 69.22% | 50.70% | 12.91% | 91.28% |
| Shared bias | 64.05% | 43.26% | 69.07% | 50.70% | 13.40% | 92.15% |
| Shuffle | 63.91% | 43.40% | 69.22% | 50.98% | 13.20% | 94.14% |
| Sharpen | 63.81% | 42.84% | 68.97% | 49.72% | 13.10% | 95.25% |

* Shared work compares attempts on requests both
  solvers solved. Step 1 cut those by 9.64% at
  10k and 9.60% at 50k. Across all requests
  the savings were 2.57% and 3.38%. At 10k
  1.56% were newly solved and 0.73% lost.
  Wrong submissions increased to 11.06% from
  10.81%. At 50k, 1.27% were gained and
  0.78% lost.
* Step 1 changed 38.54% of prices and increased
  log loss on actions of the ordinary correct
  50k solutions by 4.66%. The old practice
  searches took 1.65% fewer attempts with these
  prices. The correction itself had to collect
  those earlier searches. **Unpaid so far.**
  Neither reusing training requests nor predicting
  their answers more efficiently establishes a
  system speedup.
* Excluded training groups, with every ordinary
  answer and charge reproduced. Full counts matched
  recursive counts and all returned programs were
  regraded. Registered in `d0f5538e`. See
  `d28qu-practice.json`, `d28qu-frozen.json`,
  `d28qu-results.json`, `launch/d28quprobe.py`,
  `launch/d28qufirst.py`, `launch/d28qufit.py`,
  `launch/d28qugrid.py`, `launch/d28quscore.py` and
  `launch/plot-learning-the-price-of-competition.py`.
  2026-12-30 Pacific.

## Before applying the work correction to the full solver

* Retain the same frozen corrections. Change prices
  in the combined solver including subquestions.
  Preserve learned stopping, backward work, indexed
  searches and a final formula. Compare with the
  unchanged learner on the same excluded training
  groups at 10k and 50k. Primary uses the step of 1
  from full competing trees. Include 0.5 and both
  scales for last calls and shared bias. Compare
  to shuffled corrections and sharpening at 1.
  The preconditioner and centering stay the same.
* Require parity with prior weights and every
  ordinary program and work count. Freeze submissions
  before regrading. Pair by source. I expect a
  smaller but still positive gain at 4+. Check
  whether work decreases on the remaining searches
  and whether it goes into wrong answers.
* Investigate cheaper ways of estimating the update
  if a method gains at least 0.50 points with a
  positive change at 4+ at either limit and loses
  at most 0.25 points overall at the other, or
  saves 10% of attempts on shared successes while
  preserving overall solves at both. Otherwise
  separate the discovery effect from changes of
  answer before attempting further optimization.
  Retain ordinary learning for deployment until
  the cost of the correction is covered. No dev
  or test. Prefix `d28qv`. 2026-12-30 Pacific.

## The correction also helps the stronger solver

![Learning from competition with backward search and subquestions](../reports/learning-value-20261221/pricing-competition-with-backward-search.png)

**Look for cheaper estimates.** The full step
gained 0.73 points [0.15, 1.33] at 10k and
0.44 [−0.14, 1.02] at 50k, with gains at 4+
of 1.54 [0.29, 2.84] and 1.54 [0.42, 2.75].
The simpler final-call count at the same scale
gained 0.97 [0.35, 1.63] and 0.24 [−0.34, 0.84].
The differences between those two methods are
uncertain. Both beat sharpening at 10k.

| Update | 10k | 4+ | 50k | 4+ | Wrong at 50k | Work at 50k |
|---|---:|---:|---:|---:|---:|---:|
| None | 72.04% | 53.51% | 75.11% | 59.41% | 17.78% | 100.00% |
| Full, 1 | 72.77% | 55.06% | **75.55%** | **60.96%** | 17.68% | 96.27% |
| Full, 0.5 | 72.43% | 54.92% | 75.35% | 60.53% | 17.63% | 96.17% |
| Last calls, 1 | **73.02%** | **55.48%** | 75.35% | 60.53% | 17.78% | 95.55% |
| Last calls, 0.5 | 72.72% | 54.78% | 75.40% | 60.39% | 17.54% | 96.39% |
| Shared bias, 1 | 72.82% | 55.34% | 75.26% | 60.67% | 17.88% | **95.32%** |
| Shared bias, 0.5 | 72.53% | 54.78% | 75.11% | 59.97% | 17.68% | 96.79% |
| Shuffle, 1 | 72.33% | 54.07% | 74.62% | 59.27% | 18.02% | 96.80% |
| Sharpen, 1 | 71.89% | 53.93% | 74.67% | 58.85% | 18.56% | 97.73% |

* At 10k the full step recovered 0.58% from
  blanks and lost 0.15% to blanks. It corrected
  0.78% of submissions and spoiled 0.49%. At
  50k the corresponding shares were 0.19%, 0.10%,
  0.93% and 0.58%. The stronger search leaves
  less scope to gain by filling blanks.
* Work counts all deployment attempts compared
  with the unchanged solver. At 50k the full step
  cut attempts by 5.51% on common successes,
  6.21% on identical correct programs and 3.73%
  overall. Those figures still omit the extra
  practice needed for the correction. No clock
  comparison or dev result.
* Reconstructed every previous update and
  matched the unchanged solver's programs, calls
  and grades. Registered in `6408a494`. See
  `d28qv-frozen.json`, `d28qv-results.json`,
  `launch/d28qvgrid.py`, `launch/d28qvscore.py`
  and `launch/plot-pricing-competition-with-backward-search.py`.
  2026-12-30 Pacific.

## Before predicting competition without more practice searches

What if a predicted distribution over actions
already contains most of what the update needs?
The last-call correction at each training request
subtracts the observed frequencies of attempts
from the current probabilities. Replacing the
observed frequencies with a uniform distribution
will also concentrate probability on likely actions.
The change depends on the probability itself,
whereas changing temperature acts on log odds.

* Keep the same fitted learner. Use only the
  original verified teaching requests that
  contributed to the price fit, with equal weights.
  This permits reuse of the existing features.
  Try scale 1 with uniform exposure, the action
  prior, the mean distribution predicted over
  teaching requests, and probabilities proportional
  to the square root of the current probabilities.
  The latter models a wider distribution of
  competitors while retaining conditional variation.
* Also count possible calls with just the raw
  inputs. Give each constant one opportunity.
  Count choices of appropriately typed inputs
  with replacement and unordered pairs for a
  commutative binary operation. Compare ordinary
  normalized opportunity counts and counts weighted
  by current probabilities. Train an intercept
  alone using uniform exposure too. Compare
  the resulting price changes with the earlier
  correction from final calls. Include the actual
  final-call update restricted to the same
  teaching requests as a diagnostic. No new
  execution in any of these fits.
* Repeat both combined-solver limits, prices
  and controls on excluded training sources.
  Freeze choices before grading. Expect opportunities
  to predict part of the gain. Take the cheapest
  estimate that adds at least 0.50 points at one
  limit, improves 4+ there, and loses no more
  than 0.25 points overall at the other into
  a full timing, preferring uniform then prior,
  predicted mean, square root, raw opportunities
  then weighted opportunities and the simpler
  intercept if it passes. If only observed counts
  help, estimate them from less practice. Require
  positive paired lower bounds and 4+ improvement
  at covered cost before any dev proposal. No dev
  or test here. Prefix `d28qw`. 2026-12-30 Pacific.

## Simple estimates miss much of the improvement from observed calls

![Comparing measured and predicted competition](../reports/learning-value-20261221/guessing-which-calls-compete.png)

**Keep some measurement.** On the same verified
requests, using observed final calls gained 0.78
points [0.10, 1.48] over a uniform estimate at
10k. At 4+ the difference was 1.54 [0.14, 2.95].
At 50k the estimates were 0.15 [−0.49, 0.79]
and 1.12 [0.13, 2.26]. The comparison with
all combinations of actual inputs was less
clear at 10k, +0.68 [0.00, 1.40].

| Estimate | 10k | 4+ | 50k | 4+ | Prices changed |
|---|---:|---:|---:|---:|---:|
| No update | 72.04% | 53.51% | 75.11% | 59.41% | 0.00% |
| Uniform | 72.04% | 53.93% | 74.87% | 59.13% | 86.93% |
| Prior | 71.70% | 53.37% | 74.53% | 58.29% | 81.29% |
| Mean prediction | 71.65% | 53.23% | 74.53% | 58.29% | 80.34% |
| Square root | 72.28% | 54.49% | 74.87% | 59.41% | 79.97% |
| Input combinations | 72.14% | 53.93% | 74.77% | 58.99% | 77.19% |
| Weighted combinations | 72.28% | 54.07% | 74.96% | 59.55% | 35.12% |
| Uniform, intercept only | 72.48% | 54.07% | 75.26% | 60.11% | 90.37% |
| Observed, verified requests | 72.82% | 55.48% | 75.01% | 60.25% | 31.36% |
| Observed, all practice | **73.02%** | **55.48%** | **75.35%** | 60.53% | 39.48% |

* Price change compares rounded costs to the
  original model. The cosine with the measured
  price changes on all practice reached 66.63%
  using real calls on just verified problems.
  The best estimate without calls reached 48.97%,
  counting input combinations. The uniform
  intercept alone missed the solve threshold.
* Both archived controls reproduced exact programs
  and attempts. No new grades in the updates.
  All results use the combined solver with
  excluded training groups. No timing claim.
  Registered in `b5833d07`. See `d28qw-frozen.json`,
  `d28qw-results.json`, `launch/d28qwfit.py`,
  `launch/d28qwgrid.py`, `launch/d28qwscore.py`
  and `launch/plot-guessing-which-calls-compete.py`.
  2026-12-30 Pacific.

## Before shortening the observation pass

* Reconstruct the call mix on each earlier
  practice request up to 64, 256, 1024 or 4096
  forward attempts, keeping the first fit.
  Require matching programs and charges against
  direct runs at the cutoffs. Use all practice,
  including unverified submissions and misses.
  Keep scale 1. Compare tracing every operation
  in the tree to observing just the final call
  in each proposal. No new labels.
* Estimate how close the original correction
  is on practice and how much observation work
  remains. Compare shortening every observation
  to using the full search on a random 1.5625%,
  6.25% or 25% of requests at the same maximum
  allowance. Use seed zero and the same nesting
  in each fold. Preserve the contribution of
  the data relative to ridge regularization by
  multiplying sampled weights by the inverse
  fraction. Standardize with the original fit
  as before.
* Use all short observations and the 6.25%
  sampling control at both deployment limits
  on the same excluded groups. Also try an
  intercept alone on that sample. Expect the
  256 prefix to retain at least half the gain
  at 10k from final calls at 4096. Take the
  shortest all-request prefix with a gain of
  at least 0.50 points at either budget, a
  positive change at 4+ there and no loss above
  0.25 points overall at the other to timing.
  Prefer final calls in a tie. If sampling alone
  passes, require repetition on seeds 1 and 2
  before timing. Charge all practice and fitting
  costs against longer ordinary search. No dev
  or locked test. Prefix `d28qx`. 2026-12-30 Pacific.

## Brief searches on every problem keep most of the improvement

![Reducing the cost of measuring competition](../reports/learning-value-20261221/brief-practice-observations.png)

**Time the shortest prefix using final calls.**
At 10k deployment attempts the 64 prefix gained
0.93 points [0.29, 1.60] overall and 2.11
[0.86, 3.40] at 4+. At 50k the estimates were
+0.24 [−0.39, +0.87] and +1.40 [0.28, 2.58].
At 10k, wrong answers stayed at 16.07%, attempts
fell 2.68% and VM calls fell 2.30%. At 50k, wrong
answers rose from 17.78% to 17.88%, attempts fell
4.47% and VM calls fell 4.30%. Extra fitting and
observations are still unpaid.

| Observe | Work | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|---:|
| None | 0.00% | 72.04% | 53.51% | 75.11% | 59.41% |
| Final, 64 | 3.40% | **72.97%** | **55.62%** | **75.35%** | **60.81%** |
| Final, 256 | 10.59% | 73.11% | 55.76% | 75.40% | 60.67% |
| Final, 1024 | 32.34% | 72.92% | 55.34% | 75.45% | 60.67% |
| Final, 4096 | 100.00% | 73.02% | 55.48% | 75.35% | 60.53% |
| Tree, 64 | 3.40% | 72.77% | 55.20% | 75.16% | 60.67% |
| Tree, 256 | 10.59% | 72.72% | 55.34% | 75.16% | 60.53% |
| Tree, 1024 | 32.34% | 72.72% | 55.20% | 75.21% | 60.53% |
| Tree, 4096 | 100.00% | 72.77% | 55.06% | 75.55% | 60.96% |
| Sample, final | 6.01% | 72.53% | 54.07% | 75.16% | 59.27% |
| Sample, tree | 6.01% | 72.38% | 53.93% | 75.11% | 59.13% |
| Sample, intercept | 6.01% | 72.53% | 53.93% | 75.35% | 59.69% |

* Work measures attempts relative to observing the
  same problems up to 4096, averaged over splits.
  On practice, cosine similarity of the rounded
  final-call price changes with 4096 was 87.51%,
  91.87% and 96.78% for prefixes of 64, 256 and
  1024. Sampling 1.5625%, 6.25% or 25% at 4096
  gave 24.89%, 43.65% and 72.48% for 1.17%,
  6.01% and 25.27% of the work. For trees the
  similarities were 86.22%, 90.44%, 95.94% and
  26.54%, 49.32%, 77.86% respectively.
* On excluded problems the shortest final-call
  update had 86.69% similarity with the longest
  one, versus 48.30% for the 6.25% sample.
  Sampling concentrates work on fewer problems
  and misses distinctions relevant to the prices.
  The 256 prediction passed. The sample alone
  missed the advance rule. No new labels.
* The first replay compared Python tuples with
  stored lists. After normalizing, all cutoff
  programs and charges matched. The first cosine
  calculation for excluded problems used the tree
  norm for a final-call reference. The correction
  reproduced every other statistic and checked
  the reference against itself. Use
  `d28qx-verified-results.json`. Registered in
  `b2dac1b6`. See `d28qx-practice.json`,
  `d28qx-frozen.json`, `launch/d28qxfirst.py`,
  `launch/d28qxfix.py`, `launch/d28qxfit.py`,
  `launch/d28qxgrid.py`, `launch/d28qxscore.py`,
  `launch/d28qxcorrect.py` and
  `launch/plot-brief-practice-observations.py`.
  2026-12-30 Pacific.

## Before charging for brief observations

* Repeat 20k practice with selective verification
  and the combined solver at 10k on the same
  excluded training sources. Compare unchanged
  prices with a single update from the first
  64 attempted calls per practice request,
  stopping at a visible solution. Keep scale 1
  and count final calls. Check learned functions,
  prices, programs and charges against the screen.
* Expect shorter deployment to recover some of
  the extra fit cost. Include practice, fitting
  with observations, search and grading. Share
  practice, warm compiled code on both sides,
  rotate separate processes as before and use
  medians of totals over folds. Compare both
  CPU and elapsed. Starting at 10k give ordinary
  search 11k, 12.5k, 15k, 20k, 25k, 30k, 40k,
  50k then double until it covers both clocks.
  If necessary decrement from 10k by 1k to 5k
  then halve to find an affordable point. Choose
  by time alone. Independently regrade.
* Advance to training tune for at least +0.50
  points overall with a positive paired lower
  bound and positive 4+ change at the first
  covering cost. If cost consumes the gain, use
  these measurements to decide whether to reduce
  the cost or to change what gets learned.
  No dev or test. Prefix `d28qy`.
  2026-12-30 Pacific.

## Brief observations still cost too much

![Practice and deployment under the same clocks](../reports/learning-value-20261221/paying-for-brief-observations.png)

**Keep the ordinary fit.** At 10k the gain of
0.93 points repeated. At the largest ordinary
limit affordable on both median clocks, the
change from adding the correction was −0.54
[−1.20, +0.10] overall and −0.98 [−2.29, +0.28]
at 4+. The correction gave 0.44 points fewer
wrong submissions [−1.07, +0.19]. At 30k, where
both ordinary costs covered the corrected job,
the correction lost 1.51 points [−2.32, −0.73]
overall and 2.53 [−4.25, −0.95] at 4+.

| Procedure | Attempts | Solve | 4+ | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Corrected | 10k | 72.97% | 55.62% | 16.07% | 100.00% | 100.00% |
| Ordinary | 10k | 72.04% | 53.51% | 16.07% | 96.20% | 93.56% |
| Ordinary | 11k | 72.53% | 54.49% | 16.12% | 96.70% | 93.62% |
| Ordinary | 12.5k | 72.72% | 54.92% | 16.42% | 99.07% | 95.08% |
| Ordinary | 15k | 73.50% | 56.60% | 16.51% | 98.83% | 95.26% |
| Ordinary | 20k | 73.94% | 57.58% | 16.66% | 100.81% | 96.14% |
| Ordinary | 25k | 74.23% | 57.72% | 17.15% | 104.16% | 99.08% |
| Ordinary | 30k | 74.48% | 58.15% | 17.34% | 106.83% | 100.38% |

* Observations raised fit CPU by 108.27% and
  elapsed by 36.81%. Deploying at 10k saved
  1.56% CPU and 1.57% elapsed. The whole job
  still used 3.95% more CPU and 6.88% more
  elapsed than ordinary 10k. Try sharing
  observations before attempting to increase
  the amount of work on individual problems.
* The 15k control exceeded the CPU allowance by
  1.46% in one rotation. As an extra sensitivity
  check, the highest ordinary limit fitting every
  rotation was 11k. The correction then gained
  0.44 [−0.15, +1.04] overall and 1.12 [0.00,
  2.25] at 4+. No reliable advantage. The 30k
  elapsed crossing was also close.
* Verified recorded call counts, learned prices,
  stopping models and all practice decisions.
  Deployed programs and charges at 10k matched
  the earlier screen. Chose costs before scoring,
  checked source exclusion and independently
  regraded all cells. No dev or test.
  Registered in `4148f1e6`. See
  `d28qy-training.json`, `d28qy-frozen.json`,
  `d28qy-results.json`, `d28qy-every.json`,
  `launch/d28qylib.py`, `launch/d28qyfit.py`,
  `launch/d28qygrid.py`, `launch/d28qyscore.py`,
  `launch/d28qysens.py` and
  `launch/plot-paying-for-brief-observations.py`.
  2026-12-30 Pacific.

## Before sharing observations between operations

One program search produces a lesson about several
operations. Can it also tell us how often a *different*
operation will compete for the same resources? This
would let us update all the prices while paying for
fewer searches.

* Stay on the same training folds with the 20k
  learner. Reuse only the shown features already
  computed when fitting the price model to verified
  practice. For seeds 0, 1 and 2 sample 6.25% of
  those requests uniformly without replacement.
  Observe final calls at 64 attempts or first shown
  fit, using the existing recordings. No extra grades.
* For each operation on each sampled problem, its
  target is its share of attempts there. Average
  targets by rounded operation price alone, then
  split by number of arguments, then by whether the
  operation can be applied directly to the inputs.
  For a finer group include two observations at its
  coarser mean. Use zero at unseen prices. Normalize
  over operations for each earlier request and fall
  back to the original probabilities for zero mass.
  Fit the correction at scale 1 on all verified
  requests using these estimates. Compare the same
  estimates with no conditional features in the
  update, using just one offset per operation.
* Compare with using the sample alone, both with
  and without features. Scale contributions by the
  inverse sampling rate. Include the original fit,
  all verified observations and the earlier all-
  practice update as references. Check recovery of
  **price changes** by cosine similarity, separately
  on the earlier requests and on unseen groups.
  Also estimate total variation from the observed
  shares on nonsampled requests with actual work.
  I expect pooling by price and number of arguments
  to recover more of the correction than updating
  from the sample alone. Accuracy takes priority
  over matching a particular correction.
* Freeze and regrade combined search at 10k and 50k
  on excluded training sources. Average seeds within
  problems and pair by generating source. Require
  ≥0.75 points overall at 10k on average with a
  positive lower bound, positive 4+ change, positive
  gain for every seed and at most 0.25 points lost
  overall at 50k. Prefer the simplest qualifying
  model, shared offset before conditional and
  sample alone before pooling by price, arity and
  accessibility. Use seed zero for timing and pay
  for the observations. No dev or test here.
  Prefix `d28qz`. 2026-12-30 Pacific.

## Argument count predicts competition better than price alone

![Estimating exposure from a sample](../reports/learning-value-20261221/sharing-observations-across-calls.png)

**The cheaper estimate improved solves but missed
the timing threshold.** Grouping by price and
argument count gained 0.54 points [0.02, 1.08]
overall and 1.31 [0.23, 2.45] at 4+ at 10k. At 50k
these became +0.24 [−0.23, +0.73] and +1.40 [0.51,
2.41]. Its advantage over directly using the same
sample was uncertain overall at both limits.
At 50k on 4+ it gained 0.94 [0.18, 1.76] over that
control. No claim about CPU or elapsed.

| Update | Similarity | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|---:|
| Ordinary | — | 72.04% | 53.51% | 75.11% | 59.41% |
| Direct sample | 41.23% | 72.30% | 53.93% | 75.29% | 59.88% |
| Price | -2.94% | 72.27% | 53.89% | 75.03% | 59.74% |
| **Price and argument count** | 63.72% | 72.58% | 54.82% | 75.35% | 60.81% |
| Also input availability | 65.20% | 72.45% | 54.54% | 75.34% | 60.72% |
| Direct offsets | 35.41% | 72.32% | 54.17% | 74.78% | 59.88% |
| Price offsets | -0.80% | 71.93% | 53.65% | 74.48% | 58.71% |
| Argument count offsets | 35.37% | 72.27% | 54.63% | 74.54% | 59.27% |
| Availability offsets | 35.99% | 72.53% | 54.96% | 74.64% | 59.50% |
| All verified offsets | 38.91% | 72.63% | 54.78% | 74.87% | 60.11% |
| All verified | 100.00% | 72.72% | 55.34% | 74.91% | 60.11% |
| All practice | 75.46% | 72.97% | 55.62% | 75.35% | 60.81% |

* Similarity is the cosine of rounded price changes
  against the observed update on verified problems,
  evaluated on excluded sources. On practice the
  same comparison gave 40.60% with the sample,
  −12.85% pooling by price alone, 62.67% with
  argument count and 64.38% adding availability.
  Total variation on other verified problems
  fell from 52.36% for the original probabilities
  to 51.69%, 44.25% and 43.73% for progressively
  finer groups. A constant distribution from the
  sample scored 79.48% total variation.
* Observations used 3.28% of the attempts needed
  to observe all practice for 64 attempts each.
  The 10k solve rates with argument count were
  72.63%, 72.58% and 72.53% across seeds.
  Their average gain fell below 0.75 points.
  The 10k and 50k wrong rates were 16.22%
  and 17.73%. Deployment attempts fell 1.13%
  and 3.40% respectively. Test [the implicit
  cost of reading inputs](traced-pricing-tree-inputs.md).
* Replayed the ordinary and all-practice references,
  froze predictions, regraded and averaged seeds
  per problem before resampling sources.
  Registered in `3c647fd6`. See `d28qz-frozen.json`,
  `d28qz-results.json`, `launch/d28qzfit.py`,
  `launch/d28qzgrid.py`, `launch/d28qzscore.py` and
  `launch/plot-sharing-observations-across-calls.py`.
  2026-12-30 Pacific.

## Before counting competitors without executing programs

The [volume objective](traced-pricing-search-volume.md)
counts **all** ordered trees through an asymptotic
bound. Instead, simulate only the beginning of
the search, at the actual integer prices. Every
program with price c consists of a final operation
of price p and operands of total price c − p.
Multiplying counts of cheaper expressions gives
the number of proposals for that operation. No
additional execution is needed. Focus on competition
for the initial budget, where the learner's choice
of operations strongly influences the search.

* Use only the questions already represented in
  the verified 20k fit. For each, start with a
  read per input at price three. Count complete
  ordered expressions by price, allowing every
  operation to produce a new value. Exclude reads
  from the proposal count. Include the same
  fraction of each tied operation at the final
  price so the budget totals 64. Also try 4096.
  Ignore pruning, failures, commutative symmetry,
  merging equal values and early termination.
  No probe executions, hidden answers or timing
  features. This approximates *demand* for each
  operation under the model itself.
* Compare one undifferentiated class of operand
  against splitting integer and list expressions.
  Learn the output kind of each operation from
  the slots it fills on compressed solutions,
  including the goal. Distribute its count over
  return kinds in those proportions, equally when
  unobserved. Determine input and goal kinds from
  the first displayed example. Compare randomly
  permuting these return distributions among
  operations with identical arguments at seed 0.
  Also test giving every operation equal measure
  at its price, without paying for any arguments.
  Check small examples by independent enumeration.
* Apply the same unit update to the price model
  as for observed competitors on verified requests.
  Include ordinary prices, that observed update,
  and all-practice observations as references.
  Report distance to the measured distributions,
  price movement, combined search solve, 4+,
  wrong and work at 10k and 50k on excluded sources.
  Freeze before grading. Compare against earlier
  measurements, with no new observations used in
  the simulation.
* Predict typed counts approximate the 64-attempt
  competition better than untyped ones, especially
  on problems with one input kind. Prioritize actual
  solves. Time an unshuffled estimator if it gains
  ≥0.50 points overall with a positive source-paired
  95% lower bound and improved 4+ at either limit,
  dropping at most 0.25 points at the other. Prefer
  64 and the simplest qualifying model. To credit
  learning types also require a lead over shuffling
  and ignoring types. A change would still need to
  pay for fitting, deployment and grading and transfer
  to training tune. No dev or locked test. Prefix
  `d28rg`. 2026-12-30 Pacific.

## Counting possible programs nearly matches executing them

![Solve and other outcomes after counting competitors](../reports/learning-value-20261221/counting-possible-programs.png)

**Time the short typed count.** At 10k it gained
0.83 points [0.19, 1.48] overall and 2.25 [0.86, 3.68]
at 4+. At 50k it tied overall [−0.53, +0.53] and
gained 0.42 [−0.70, +1.55] at 4+. Its 10k lead over
ignoring types was 0.29 [−0.28, +0.85], and over
permuting inferred return kinds 0.15 [−0.20, +0.53].
The point estimates meet the screen. They leave the
contribution from learning return kinds unresolved.

| Distribution used for updating | Distance | Solve 10k | 4+ | Solve 50k | 4+ |
|---|---:|---:|---:|---:|---:|
| No update | 52.26% | 72.04% | 53.51% | 75.11% | 59.41% |
| Price alone | 74.84% | 72.09% | 53.51% | 75.06% | 59.27% |
| Untyped | 46.46% | 72.58% | 55.06% | 75.16% | 60.11% |
| Typed | 46.53% | 72.87% | 55.76% | 75.11% | 59.83% |
| Shuffled | 47.17% | 72.72% | 55.34% | 74.77% | 59.27% |
| Price alone, large | 89.96% | 72.04% | 53.93% | 74.87% | 59.13% |
| Untyped, large | 54.23% | 72.19% | 54.07% | 74.87% | 59.41% |
| Typed, large | 55.60% | 72.63% | 55.34% | 74.96% | 59.69% |
| Shuffled, large | 55.80% | 72.28% | 54.49% | 74.67% | 59.41% |
| Observe verified | 0.00% | 72.72% | 55.34% | 74.91% | 60.11% |
| Observe all | — | 72.97% | 55.62% | 75.35% | 60.81% |

* Distance is mean total variation from the observed
  operation shares on the verified practice requests,
  averaged across folds. Compare short to short
  observations and large to large. Price alone gives
  every operation one possible proposal, stopping
  at menu exhaustion when necessary. On problems
  with a single input kind, typed distance at the
  short limit was 41.32% vs 41.11% for untyped.
  Predicting operation shares did **not** improve
  as expected from modeling types. At the large
  limit even the original model at 48.95% was closer
  to the observed distribution than every counting
  method.
* Short typed counting changed 50.96% of prices.
  Its changes had just 41.80% cosine similarity
  with the observed all-practice correction. At
  10k attempts fell 2.09% but executions rose
  1.82% and wrong answers rose from 16.07% to
  16.27%. No timing conclusion. At 50k attempts
  fell 5.40%, executions fell 1.80% and wrong
  answers rose from 17.78% to 18.12%.
* Checked counts against distinct ordered trees
  on small grammars, including fractional ties.
  Matched the ordinary solver and the all-practice
  observation control, froze answers then regraded.
  No dev or test. Registered in `064d6079`. See
  `d28rg-frozen.json`, `d28rg-results.json`,
  `launch/d28rgcore.py`, `launch/d28rggrid.py`,
  `launch/d28rgscore.py` and
  `launch/plot-counting-possible-programs.py`.
  2026-12-30 Pacific.

## Before charging for simulated competition

* Repeat 20k practice on the same excluded training
  sources. Time the combined solver at 10k using
  the short typed count at the end of the ordinary
  fit. Share compressed paths and standardized
  features. Keep the price model and stopping
  interface unchanged. Require the same rounded
  prices, programs and charges as in the screen.
  No competition records used in the timed fit.
* Compare repeated whole jobs with ordinary search,
  charging practice, fit, solve and grading. Share
  practice per rotation. Use fresh processes, warm
  compiled code, rotate order and take medians over
  rotations of totals across folds. Bracket 10k
  with 10.5k, 11k, 12.5k, 15k, 20k, 25k, 30k, 40k,
  50k then double, or decrease in 1k steps to 5k
  then halve. Freeze before regrading. Show both
  the largest affordable ordinary limit and the
  first covering both clocks. Check each rotation.
* Predict a smaller overhead than actually observing
  the calls. Advance to training tune if at the
  first covering cost the advantage is at least
  0.50 points with positive source-paired 95%
  lower bound and positive 4+ change. Otherwise
  ask where the time went. No dev or locked test.
  Prefix `d28rh`. 2026-12-30 Pacific.

## Counting costs less than observing but extra search catches up

![Matched costs for counted and ordinary runs](../reports/learning-value-20261221/paying-to-count-programs.png)

**Keep ordinary fitting.** At the first ordinary limit
covering both median clocks the estimated advantage
was 0.15 points [−0.44, +0.73] overall, 0.84
[−0.42, +2.14] at 4+. Wrong submissions decreased
by 0.15 [−0.39, +0.70]. The advantage over the
largest ordinary limit affordable on both clocks
was 0.83 [0.19, 1.48] overall and 2.25 [0.86, 3.68]
at 4+. These bracket the tradeoff. The former
comparison missed the screen.

| Procedure | Solve | 4+ | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|
| Count, 10k | 72.87% | 55.76% | 16.27% | 100.00% | 100.00% |
| Ordinary, 10k | 72.04% | 53.51% | 16.07% | 98.87% | 97.75% |
| Ordinary, 10.5k | 72.33% | 53.93% | 16.12% | 101.47% | 99.48% |
| Ordinary, 11k | 72.53% | 54.49% | 16.12% | 101.84% | 99.52% |
| Ordinary, 12.5k | 72.72% | 54.92% | 16.42% | 103.07% | 100.78% |

* Simulating calls added 6.81% CPU and 7.29%
  elapsed to the price fit. Observing actual calls
  previously added 108.27% and 36.81%. Counting can
  share the verified paths and the standardized
  matrix. It only estimates shares for requests
  used in the original fit. The [earlier
  observer](#brief-observations-still-cost-too-much)
  ran on all practice. Deployment at 10k still
  cost 1.74% more CPU and 1.89% more elapsed,
  leaving a whole-job increase of 1.14% and
  2.30% respectively.
* Ordinary 10k was cheaper in every rotation.
  The 10.5k point too was cheaper on both clocks
  in one rotation. At 12.5k it cost more CPU in
  every rotation but in one used 0.15% less
  elapsed. Small timing margins affect the
  comparison. Chose limits on times alone.
  Confirmed source exclusion, original fits and
  decisions, and repeated the grades independently.
  No tune, dev or locked test. Registered in
  `05e36046`. See `d28rh-training.json`,
  `d28rh-frozen.json`, `d28rh-results.json`,
  `d28rh-every.json`, `launch/d28rhfit.py`,
  `launch/d28rhgrid.py`, `launch/d28rhscore.py`,
  `launch/d28rhsens.py` and
  `launch/plot-paying-to-count-programs.py`.
  2026-12-30 Pacific.
