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
