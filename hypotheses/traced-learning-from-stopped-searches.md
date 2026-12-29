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
