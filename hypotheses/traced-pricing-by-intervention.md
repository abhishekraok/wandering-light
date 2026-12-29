# Which learned functions earn an early place in search?

## Before pairing randomized prices on practice

A shortcut can [save work when it appears and cost work on other requests](traced-need-for-an-invention.md#calls-save-search-where-they-appear-and-cost-search-elsewhere).
[Ranking by predicted use](traced-conditional-library.md#a-small-active-set-works-better-with-the-question-but-saves-little-time)
did little against the full library. [Ranking by work saved](traced-need-for-an-invention.md#earlier-work-predicts-gains-even-when-it-predicts-little-about-use)
separated requests but choosing between two entire policies did not pay.
Try to learn which *individual operations* should wait, without
ever removing them. The distinction between the outcome and the
effect of changing a decision motivates this experiment. See
[Nie and Wager](https://arxiv.org/abs/1712.04912) for centered
treatment estimation. Here we can intervene directly and pair
outcomes on an identical request.

* For each source fold of traced mining, take the [verified one-pass library](traced-refining-examples.md#the-verified-learner-keeps-6750-on-dev-at-lower-cost)
  trained on its complement. Use `tlv0` models and the corresponding
  exclusions from `folds.json`. These comparisons become training
  data. Use only training tune for the first downstream screen.
  Never use dev or test for fitting, selection or this pilot.
* For each held-out practice request, choose independently which
  invented operations to delay by six price units, with probability
  50%. Repeat on exactly the complement, keeping all other prices
  fixed. Use two independent pairs (seed 28120 and 28121), plus the
  original prices. Freeze 25k attempts, lift, joins at 10%, lazy
  scheduling, caching, delayed consumption by type and incremental
  join indexing. Preserve the regular grader and independently audit.
  Use separate processes and charge both clocks per cell.
* Record assignments, original prices and visible descriptors before
  search. Keep unsuccessful searches and assignments that never occur
  in a solution. For each pair form the difference in summed features
  of delayed actions. Include price, gain over the original expansion,
  syntax, types, prior use, fit to the request and the other available
  operations. Learn one linear effect per feature, shared across
  functions. Constant shift, solve, wrong, log CPU and execution effects
  are estimable separately. The primary target rewards solves minus
  0.1 times mistakes minus 0.04 per doubling of CPU with a 0.2 ms
  floor. Use ridge with one tenth of the average diagonal of the
  Gram matrix as penalty. No identities of requests or generators
  in the predictor. Check cross-pair and held-out-fold predictions.
* Expect more variation in cost than solves. Report how often
  changing prices changes the submitted program, grade, and work,
  relative to the original and within pairs. Continue to a tune
  screen if at least 1% of outcomes change between assignments
  or the typical pair changes executions by at least 5%. Give
  uniform, frequency and random prices the same controls. The
  diagnosis does not establish that extra practice pays. Require a
  paid comparison before recommending a solver. Evidence directory
  `checkpoints/learning-value-20261221/` in the main checkout.
  Prefix `d28a`. 2026-12-28 Pacific.

## Changing which functions wait changes solves. Predicting the change is harder

| Compared on held-out practice | Returned program changes | Grade changes | Solve flips | Median execution change |
|---|---:|---:|---:|---:|
| Complementary assignments | 25.16% | 5.21% | 4.60% | 8.23% |
| One assignment vs original | 14.15% | 2.86% | 2.50% | 10.71% |

Grade distinguishes solve, wrong, and no submission. Program includes
abstaining. Execution change divides the absolute difference by the
larger amount. On length 4+ the complementary solve flip rate was
6.46%. Pooled over assignments, delays **hurt** the original policy.
Solve fell from 73.40% to 72.86%, wrong rose from 16.51% to 16.82%
and executions grew 4.08%. This measures sensitivity, not improvement.

With a different pair of coin draws on the same requests, correlations
of predicted with realized change were 0.292 on log executions, 0.128
on log CPU, 0.001 on solves and 0.001 on the combined reward. Holding
out a whole source fold gave 0.280, 0.109, −0.030 and −0.035 respectively.
Treat this last check as transfer of a pricing rule. The libraries on
the other folds have seen the held-out sources during construction.
Both comparisons exclude the separate tune split. An intervention can
matter a lot even when it gives a poor label for credit assignment.

Independent regrades agreed throughout. See `d28a-data.json`,
`audit-d28a{0,1,2}.json`, `d28aeffects.json` and
`launch/d28{aentry,agrid,feat,analysis}.py`. The search cells alone
cost 244.56 CPU seconds and 37.90 elapsed seconds in total.

## Before deploying the rule to training tune

Freeze the effects and use the original full-mining `tlu0-split-library.npz`
on tune. Keep the same settings at 50k attempts. Delay the half with
the highest predicted reward from waiting. Compare choosing by predicted
execution savings, CPU savings, low prior probability, low conditional
probability or a fixed random ordering per request (seed 28122).
Include the opposite execution ranking, a uniform delay of six
and unchanged prices. Break ties by the same random order. Also try
centering the execution and reward contrasts at the original prices
(±3, minimum three). Give the ordinary solver a clean clock. Record
decision cost in every intervention. Expect the execution contrast to
beat random on work but a smaller difference against conditional prices.

Rotate three repeats, pair on request, resample generator sources, record
wrong and length 4+ separately. Continue a learned rule to a higher
budget only with +0.5 solve points at no higher CPU and elapsed, or
at least 5% savings on both clocks without a solve loss, against
unchanged prices. Also require no loss beyond half a point on length
4+, no more than half a point extra wrong, and an edge over a simpler
price ranking (solve, or both clocks without solve loss). If nothing
passes, move to a richer source of supervision before paying extra
practice. Prefix `d28b`. 2026-12-28 Pacific.

## The original prices already separate useful functions on tune

[![Training tune after paired interventions](../reports/learning-value-20261221/pricing-interventions.png)](../reports/learning-value-20261221/pricing-interventions.png)

**Keep the original prices.** The execution ranking beat random
on solve and work. Its 74.23% still trailed the original 74.57%
by 0.34 points [−1.10, 0.00]. It saved 0.52% executions but
added 2.97% CPU and 0.57% elapsed. Reversing that ranking lost
3.44 points [−6.02, −1.28] vs the original. Delaying the
conditionally most expensive functions preserved 74.57% and
saved less than 2% on either clock. Raising every price in
the learned library gave 71.82%. Centering the reward change
gave 72.51%. No learned change met the gate even before
charging for practice.

The figure shows median deployment times relative to the clean
control. Intervals are paired 95% percentiles resampling training
source solutions. All grades and all non-clock output fields
repeated exactly. Independent regrades agreed. The share of tune
requests with source code shared with the original mining set
was 0.00%. This small screen does not resolve small differences.
No dev extension. See `d28b-data.json`, `d28b-effects.json`,
`audit-d28b{0,1,2}.json` and
`launch/{d28bentry,d28bgrid,d28read,plot-pricing-interventions}.py`.
2026-12-28 Pacific.
