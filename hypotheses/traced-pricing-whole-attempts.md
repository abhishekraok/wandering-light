# Should search pay for the operations or the whole program?

## A calculation with repeated trials

A longer solution has more chances to pay
for a costly operation. How should its
learner trade that cost for the chance of
success? [Pricing during practice](traced-learning-while-practising.md)
uses a square root to damp the charge for
an expensive operation. Try deriving a rule
from the work of producing a whole solution.
[Orseau et al.](https://arxiv.org/abs/1811.10928)
study policy-guided search including repeated
sampling. This calculation uses a simplified
model as a source of prices.

For a fixed request suppose a trial draws
a string of the correct length from a common
categorical distribution $q$. It pays for
every call, including the last one. Only one
string works. Every trial is fresh. Operation
$i$ has cost $c_i>0$. Write $C=\sum_i q_i c_i$.
For the solution with counts $n_i$ and length
$d$, the expected cost until success is

$$
T = d C + (1-\prod_i q_i^{n_i}) T
\quad\Longrightarrow\quad T = \frac{d C}{\prod_i q_i^{n_i}}.
$$

This recurrence allows success and cost to
be dependent within a trial. Minimize the mean
of $\log T$ across requests, weighting each
request equally. With mean length $m\ge 1$ and
pooled operation frequencies $p_i=E[n_i]/m$,
the variable part of the loss becomes

$$
\log C - m \sum_i p_i \log q_i.
$$

In unnormalized log weights $x$ the loss is
$\log\sum_i c_i e^{x_i} +
(m-1)\log\sum_i e^{x_i} - m p^\top x$.
It is convex and strictly convex apart from
a common shift. Its stationary condition gives

$$
q_i=\frac{m p_i}{m-1+c_i/C}.
$$

For positive $p$, the sum of the right sides
increases strictly with $C$. It crosses one
between the smallest and largest costs,
so a scalar bisection suffices. Summing the
stationary equations ensures the resulting
mean cost is precisely $C$. At length one
this ranks by probability per unit cost.
With long solutions the penalty fades.

The actual bottom-up solver merges equal
values, tries programs in order and can join
partial results. It also has multiple valid
answers and does not know their length.
Use the existing solver unchanged. Success
in this model is a hypothesis about how to
order the real search.

## Before charging for whole trials in practice

* Keep the [practice schedule](traced-learning-while-practising.md#before-charging-for-costly-exploration-during-practice)
  of the earlier screen. Seed zero. Refresh
  at 12.5%, 25% and 50% of training sources.
  Estimate $p$ by the same smoothed counts
  by type and $c$ by the same observed work.
  Take $m$ from the mean number of non-read
  operations in all nonempty verified answers
  in the prefix. Check the stationary point
  and compare the model objective at each
  update. Test on training tune, 100k practice
  and deployment, selective checking, PCG
  and the full library.
* Compare the whole-trial estimate with
  the length-one rule, square-root discount,
  counts alone, the unmodified policy and
  the same estimate using length in place of
  measured work. Estimate all totals in fresh
  processes after warming the native builds.
  Check the shared start, prices, fitted
  policies, earlier controls and grades.
* Include a control using the original prior
  with measured costs and the same mean-length
  correction. It uses the lengths of early
  answers but learns no frequencies. Check
  the training cost even when the estimated
  search objective is smaller. Use the
  [same frequency estimator](traced-learning-while-practising.md#before-updating-from-counts-alone)
  and unchanged handling of input reads.
* Predict greater breadth than the one-step
  rule on longer problems. Advance a whole-trial
  rule if on tune it meets or beats ordinary
  overall and on 4+, reduces both total clocks
  by 10%, with at most 0.50 points more wrong,
  and improves on the square-root rule by
  0.50 points overall or on 4+. Also require
  that a cheaper control does not beat it in
  both solve measures. Confirm on excluded
  groups before dev. No dev or locked test
  here. Prefix `d28is` in
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Charging for the rest of the solution recovers long answers

![Pricing the whole attempt](../reports/learning-value-20261221/charging-for-whole-trials.png)

**Better than assuming one operation. No
clear gain over the square-root rule.** With
measured costs the whole-trial rule solved
74.91% overall and 66.37% at 4+ on training
tune. Assuming one operation gave 73.88%
and 64.60%. The square-root rule matched
both whole-trial scores and made fewer
mistakes. The ordinary 4+ rate was 67.26%.

| Cost rule for practice | Practice | Tune | Wrong | Total CPU | Elapsed |
|---|---:|---:|---:|---:|---:|
| Original | 69.80% | 74.91% | 17.87% | Same | Same |
| Updated counts only | 71.12% | 75.26% | 17.18% | +0.53% | +0.02% |
| One operation | 67.12% | 73.88% | 17.53% | −30.56% | −26.45% |
| Square root | 68.83% | 74.91% | 16.84% | −20.03% | −17.45% |
| Whole, fixed prior | 67.90% | 73.54% | 18.56% | −15.02% | −13.48% |
| Whole, length cost | 70.24% | 74.91% | 17.53% | −11.85% | +19.60% |
| Whole, measured cost | 68.68% | 74.91% | 17.18% | −24.83% | −21.57% |

* The measured rule brought its model's
  geometric mean cost down 4.46% relative
  to the square-root rule on the **same**
  histories. Weighted by the subsequent
  requests of each type. An independent
  fixed-point calculation checked the
  stationary condition and prices. Real
  solves versus ordinary changed by 0.00
  points [−2.28, +2.38]. All earlier controls
  matched. Verified the fitted policies and
  grades. No promotion.
* Single timings. The length rule tied ordinary
  on 4+ but incurred a real cost in grading.
  Replaying its most expensive answer used
  CPU equal to 31.57% of the original deployment
  bill for that policy. With ordinary practice
  the most expensive answer cost 1.19% of its
  deployment. The costly range computation
  was correct. It built a list only to take
  its length. Other policies solved that
  same request with arithmetic.
  This suggests looking for general ways to
  eliminate intermediate data structures.
* Registration `15cb5fad`. See
  `d28is-frozen.json`, `d28is-results.json`,
  `d28is-grader.json`, `launch/d28isgrid.py`,
  `launch/d28isteach.py`, `launch/d28isread.py`,
  `launch/d28isgrade.py`, `launch/d28isentry.py`
  and `launch/d28iscell.sh`. 2026-12-29 Pacific.
