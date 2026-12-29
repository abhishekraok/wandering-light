# Can a learner estimate the value of search from its own stopping decisions?

## Before learning from time at risk

**Ending an unsuccessful search early hides its
eventual outcome.** It does teach us that the search
has not succeeded yet. Treat the time it actually
ran as data. A policy that learns only from whether
a solution was found may keep allocating less work
to a class of problems precisely because it already
gives them little time.

[Spreading work across searches](traced-compute-allocation.md#spreading-out-the-allowance-helps-typed-lists)
assumed a similar return to doubling attempts
on every request. Learn how that return varies.
Take the idea of [allocating by marginal gain](https://proceedings.mlr.press/v306/wan26p.html)
and use the [Poisson likelihood for exposure](https://biostat.jhsph.edu/~iruczins/teaching/140.652/lecture27.pdf#page=25)
on the log of search attempts. [Adaptive allocation
with diminishing returns](https://proceedings.mlr.press/v117/fontaine20a.html)
motivates updating after each round. This problem
has early exits and the solver itself changes.

Let $b$ be the minimum allowance and $n$ the actual
attempt at a solution or stop. After $b$ attempts,
suppose a still unfinished search with observations
$x$ has a constant rate $h(x)$ of success per unit of
log effort. For a first solution indicator $y$ the
log likelihood up to constants is

$$
y \log h(x) - h(x) \log(n/b).
$$

The marginal probability of success per further
attempt given the search is still running is then
approximately $h(x)/n$. If cost per attempt is
$c(x)$, buy attempts to a limit proportional to
$h(x)/c(x)$. This is a model, with no assumption
that the search really is memoryless. A censored
history can miss gains above a cutoff. A learner
that stops immediately after $b$ gets no exposure
with which to revise its estimate.

* Start with the [uninterrupted typed list streams](traced-compute-allocation.md#a-large-extension-fails-to-transfer-to-typed-lists).
  Use only earlier batches for updates. Keep the
  recorded learning history for action prices in
  this replay. Learn the allocator anew seeing
  only the part of a search it actually selected.
  Use 256 as the decision point, nominal 512,
  maximum 1,024. Start from 512. Multiply by the
  median earlier prefix CPU divided by the current
  prefix CPU and the predicted rate divided by
  the earlier pooled rate. Round to a whole call
  and clip to the available range.
* Fit a log-linear rate using visible price
  features and the log of prefix CPU, distinct
  states and next priority. Standardize on earlier
  requests at risk, floor scales at 0.25 and use
  ridge 16 on slopes. Add a half event over four
  log units at the mean to stabilize the intercept.
  Compare request alone, search observations alone,
  rate alone, cost alone, a square root on the
  combined ratio, and a shuffle of earlier outcomes
  with their exposures. Also try pretending that
  a stopped miss consumed the maximum and giving
  the learner the entire logged history on earlier
  requests. These last two are diagnostics.
* Score exact first hits under the assigned limits.
  Interpolate CPU and summed wall between marks,
  including the actual terminal attempt as an
  endpoint. Compare to the best two-limit uniform
  mixture within both prices, using the recorded
  limits. Inspect log likelihood on all recorded
  later outcomes and what fraction of the possible
  log exposure was seen. Resample by input root,
  holding policies and costs fixed with orders
  together. Use both discovery goal sets. The
  second reuses roots. This replay excludes
  overhead, and earlier prices can have benefited
  from work the new allocator would have skipped.
* Expect at least 0.50 points over matched uniform
  and 0.25 points more gain than cost alone, with
  no 4+ loss, on both sets. Take the primary rule
  to a live timing and stack transfer if it passes.
  Try the smaller feature sets or damped version if
  only they pass. Require a positive paired lower
  bound over shuffled evidence on both sets for
  attributing the gain to the learned ranking,
  and separately over treating a miss as a full
  effort for a claim about censoring. Use the
  difference of gains over each rule's own matched
  mixture for these comparisons. No dev or locked
  test. Evidence in `checkpoints/learning-value-20261221/`,
  prefix `d28cg`. 2026-12-29 Pacific.

## Accounting for early stops helps but cuts off later learning

**Prefer the cost rule.** Using the actual time
without a hit beat pretending every miss ran to
the full limit. The learned rule still allocated
too little search to learn well. Among searches
that reached the decision, it ended 69.71% on
original goals and 58.93% on changed goals
immediately. It observed only 14.36% and 20.87%
of the log exposure available from full searches.
Using cost alone gave 47.36% and 48.00%.

| Typed list replay | Original hit | Gain in points | Changed hit | Gain in points |
|---|---:|---:|---:|---:|
| Cost alone | 40.35% | +0.26 | 39.22% | +0.38 |
| Learn rate and cost | 37.64% | +0.02 | 36.99% | −0.05 |
| Use request features for rate | 37.93% | −0.30 | 36.84% | −0.39 |
| Use prefix features for rate | 39.93% | +0.16 | 39.15% | +0.40 |
| Rate alone | 37.66% | −1.05 | 36.56% | −0.31 |
| Square root of combined ratio | 38.67% | −0.19 | 37.84% | +0.01 |
| Shuffle earlier events and exposure | 39.47% | −0.62 | 38.48% | −0.43 |
| Count stops as full misses | 38.72% | −0.45 | 37.43% | −0.66 |
| Supply earlier histories in full | 40.04% | +0.61 | 39.27% | +0.32 |

Gains compare each rule to its own best
two-limit mixture within summed search CPU and
wall. The 95% intervals resample input roots
holding choices fixed and combining orders.

* Relative to counting every miss as a full
  effort, the learned rule gained 0.48
  [0.14, 0.81] and 0.61 [0.29, 0.95] points
  in these matched comparisons. Against shuffled
  histories the estimates were +0.64 [0.17, 1.12]
  and +0.38 [−0.08, 0.83]. The second interval
  includes zero. Neither the primary model nor
  any simpler one passed the screen.
* The primary model's negative log likelihood
  for full later histories was 14.86% and
  14.65% higher than pooled predictions updated
  with the cost rule. Counting every miss in full
  raised it by 41.58% and 47.07%. The extra
  information diagnostic, seeing the outcomes of
  all earlier searches up to 1,024, still had
  2.64% and 2.07% higher loss. All use the same
  event and log-exposure terms without constants.
* A first hit is scored on the supplied list.
  The original action-price histories remain
  fixed. Searches whose allocated work changes
  would also change later prices in a live job.
  Costs use interpolation, exclude the fits and
  do not support an efficiency claim. Uniform
  limits reproduced the earlier replay exactly
  within rounding. The replay used an independent
  core during the practice comparison.

[Figure](../reports/learning-value-20261221/stopped-searches.png).
See `d28cg-results.json`, `d28cg.log`,
`launch/d28cgrate.py`, `launch/d28cgdata.py`
and `launch/d28cggrid.py`. 2026-12-29 Pacific.

## Before calibrating on earlier decisions

The pooled estimate divides total hits by total
exposure. A rule that continues only promising
searches can give high-rate requests more exposure
and raise its own denominator for the next decision.
It may also exaggerate differences between requests.
Can we learn how much to trust its predictions from
decisions made before the outcomes arrived?

* Keep the same streams, logs, model, clipping,
  grouping and price controls. Use the predicted
  log rate difference from the mean **request**
  at each update. The exponential of this difference
  is a multiplier on the cost-only allowance. Test
  slope one and one half. Keep the full adjustment
  for cost in both. Compare the old model and cost
  rule, reproducing their decisions.
* Primary method. Keep the log rate differences
  announced before each previous batch. Fit a
  single slope between zero and one by the earlier
  exposure likelihood with a free intercept and a
  unit ridge penalty on the slope. Use zero until
  there is evidence. Use the resulting slope and
  current model to assign the next allowances.
  As controls calibrate with shuffled histories
  and also learn a slope using only prefix features.
  For a diagnostic use all earlier exposures up
  to the full limit, with no credit for efficiency.
* Compare the share immediately stopped, exposure,
  log loss against the same pooled control, gains
  over matched uniform and the difference of gains
  against time alone. Expect the learned slope to
  recover at least 40% exposure and first improve
  log loss. Require at least 0.50 points over
  uniform and 0.25 additional over cost on both
  streams with no 4+ loss before a live test,
  as above. Require a positive lower 95% bound
  on both streams over the fixed slopes to claim
  an advantage for learning the slope. No dev
  or locked test. Prefix `d28ch`.
  2026-12-29 Pacific.

## Recalibration restores exposure but does not beat cost alone

**Most of the missing evidence came back simply
by changing the reference for predicted rates.**
With a common adjustment for cost, using the mean
request as the reference raised the fraction of
available log search time observed from 14.36% to
45.07% on original goals and 20.87% to 48.21% on
changed goals. Learning how large an adjustment
to trust also reduced forecasting error, but left
no reliable gain over adjusting for CPU alone.

| Typed list replay | Original hit | Gain in points | Changed hit | Gain in points |
|---|---:|---:|---:|---:|
| Cost alone | 40.35% | +0.26 | 39.22% | +0.38 |
| Original pooled reference | 37.64% | +0.02 | 36.99% | −0.05 |
| Mean request, full slope | 40.76% | +0.10 | 39.45% | −0.37 |
| Fixed half slope | 40.62% | +0.20 | 39.52% | +0.18 |
| Learn slope from earlier forecasts | 40.53% | +0.21 | 39.38% | +0.32 |
| Learn from prefix features only | 40.37% | +0.22 | 39.41% | +0.35 |
| Shuffle rate model's training labels | 40.30% | +0.20 | 39.33% | +0.41 |
| Learn with full earlier histories | 40.57% | +0.47 | 39.41% | +0.50 |

* Learning the slope gave 46.97% and 48.13%
  exposure. Immediate stops fell to 13.14% and
  10.02%. Mean fitted slopes were 0.28 and
  0.19. Log loss on full later outcomes changed
  −0.29% and +0.54% against the same pooled
  cost-only predictor. Full slope increased it
  9.02% and 9.49%. The forecast improvement
  over the pooled predictor was inconsistent.
* The gains in the table use each rule's best
  affordable uniform mixture. Differences of
  gains against cost alone were −0.05 points
  [−0.35, 0.26] and −0.06 [−0.29, 0.18].
  Against full slope they were +0.11
  [−0.28, 0.50] and +0.70 [0.29, 1.12].
  Against a fixed half they were +0.01
  [−0.27, 0.29] and +0.14 [−0.16, 0.44].
  No method qualified for a live trial.
* Intervals pair by input root with allocation
  histories held fixed. The two controls reproduced
  their previous rates and costs. An independent
  scalar check recovered the penalized likelihood
  optimum on a symmetric example. Same recorded
  action prices, interpolation and timing caveats
  as before. The analysis ran on a separate core
  during the practice comparison.

[Figure](../reports/learning-value-20261221/calibrating-search.png).
See `d28ch-results.json`, `d28ch.log`,
`launch/d28chmodel.py` and `launch/d28chgrid.py`.
2026-12-29 Pacific.
