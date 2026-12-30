# Which parts of a request describe every example?

## Before adapting the summary to each request

Suppose almost every displayed answer shares an
obvious property with the input. An exception
might make it clear that the apparent rule is
accidental. The usual policy stores the mean and
spread of each property. It cannot tell which
properties change **together**. Can we use those
changes to emphasize what the examples have in
common, at the same feature width?

[Murray and Perronnin](https://arxiv.org/abs/1406.0312)
pool local descriptors so they have similar dot
products with the result. Apply this idea to
examples of a requested computation. Unlike the
[earlier stability penalty](traced-consistent-views.md),
adapt the summary separately on each request,
including those the solver cannot yet answer.

* Start from the [ordinary price features](../experiments/traced_fragments/policy.py).
  For each shown pair use the description of the
  result and the relations to each argument
  averaged and maximized over arguments. Standardize
  by the center and scale of the request means
  on verified practice only. Let m be the mean of
  these vectors in a request, V the matrix of
  deviations from m divided by the square root of
  the number of examples, C = Vᵀ V. Replace m by

      u = (I + C / (a trace(C)))⁻¹ m.

  This minimizes the squared change to m plus
  the variance of the per-example dot products
  divided by a trace(C). Leave m alone for zero
  variation. Solve in example space. Keep all
  original spread and distinctness features. Use
  a = 0.1, then 1 and 0.01 to check dependence on
  regularization. Refit exactly the original
  architecture with that representation and the
  same original normalization.
* Compare shrinking only the norm to that of u,
  changing only direction, dropping off-diagonal
  entries of C, and changing the signs of its
  axes before estimating u. The sign control
  multiplies columns of V by fixed random signs,
  keeping m, individual variances and eigenvalues
  unchanged. Use seed 0. Also apply the full
  transform only when predicting, leaving the
  fit unchanged. Check the linear system, invariance
  to example order and duplication of the pairs,
  direction change and stability of dot products.
* Use the [same action predictions](traced-learning-a-basis.md#first-question-how-well-does-it-predict-actions)
  on plain 100k verified paths from excluded
  training sources. Keep PCG, penalty 16 and
  each training complement's compressed language
  fixed. Confirm the baseline. Score relative
  reduction of action log loss on all answers and
  4+, including a separate check on learned calls.
  Pair by generating program. This is a diagnostic
  conditional on a successful search.
* Expect that equalizing dot products helps on
  long programs. Advance to search for at least
  0.50% less loss overall with positive paired
  95% lower bound and improvement on 4+. Carry
  the relevant norm and sign controls. To credit
  covariance require beating both controls.
  Prefer full, direction alone, diagonal, norm
  alone then changing predictions only in the
  order of strengths above. Require a paid
  comparison before recommending any change.
  No tune, dev or locked test. Prefix `d28rj`
  under `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.

## The direction shared by examples predicts successful operations

![Action predictions from a request-dependent summary](../reports/learning-value-20261221/what-the-examples-share.png)

**Try both full adjustment and direction alone.**
At a = 0.1 these reduced pooled action log loss
by 0.52% [0.22%, 0.84%] and 0.57% [0.25%, 0.90%].
The full adjustment beat shrinking alone by 0.63%
[0.35%, 0.91%] and scrambling the correlations
by 0.50% [0.20%, 0.80%]. The reduction at 4+ was
uncertain, 0.22% [−0.25%, 0.70%] and 0.08%
[−0.45%, 0.62%]. All intervals are paired 95%
by source. This tests prediction on earlier
successes, with no credit yet for solving anything.

| Pooling at a = 0.1 | Loss reduction | Learned calls only | Mean norm retained | Dot product variance retained |
|---|---:|---:|---:|---:|
| Full | +0.52% | +0.69% | 92.60% | 5.03% |
| Direction only | +0.57% | +1.10% | 100.00% | 7.24% |
| Diagonal | +0.18% | +0.14% | 92.57% | 58.36% |
| Scale only | −0.11% | −0.36% | 92.60% | 66.38% |
| Scramble correlations | +0.02% | +0.01% | 97.96% | 91.12% |
| Full at prediction only | +0.28% | +0.75% | 92.60% | 5.03% |

Norm and variance concern just the per-example
description block. Variance is summed over requests.
Using a = 1 retained 44.72% of this variance and
improved overall loss by 0.43%. Almost eliminating
the variance at a = 0.01 left an improvement of
only 0.03%. The comparison with scale alone also
matters for the diagonal variant, which reduced
norm by a similar amount and did better.

Matched the earlier prices' fitted weights and
loss on every scoring request, reconstructed
the pooled features, and checked the direct
system, duplication and order invariance on a
regular subsample. No scoring examples in the
fit. Registered in `44499af4`. See
`d28rj-results.json`, the fold outputs listed
there, `launch/d28rjcore.py`,
`launch/d28rjgrid.py` and
`launch/plot-what-the-examples-share.py`.
2026-12-30 Pacific.

## Before using the summary during search

* Test the [combined solver](traced-pricing-answers.md#more-questions-fit-the-same-budget-and-improve-solves)
  on excluded training sources. Start from
  the same 20k practice and 10k and 50k search
  as in the [competition comparison](traced-learning-from-search-boundaries.md#counting-possible-programs-nearly-matches-executing-them).
  Also check the full 100k practice and 200k
  deployment from the combined solver. Keep the
  learned language, early decisions' predictor
  and its features fixed. Change only the model
  for pricing calls on the original problems
  and every generated question.
* Use a = 0.1, full adjustment first, then
  direction alone. Compare to the original
  learner, rescaling alone and the fixed sign
  control. Fit on the earlier verified paths
  after compression. Check the ordinary model
  and all original submissions and charges.
  Freeze all new decisions before independently
  grading. Record work and source-paired changes.
* Expect the largest gain at 10k. Time a variant
  with at least +0.50 points overall and a
  positive paired 95% lower bound at any limit,
  positive change at 4+ there and at most 0.25
  points lost at either other limit. Alternatively
  time a variant saving at least 10% of executions
  at equal or better solve, with the same loss
  tolerance elsewhere. Check the lead over scale
  alone and scrambled correlations before
  attributing it to a shared direction.
  No tune, dev or test. Prefix `d28rk`.
  2026-12-30 Pacific.

## Better action prediction did not improve live search

![Solve rates using the different summaries](../reports/learning-value-20261221/pooling-live-search.png)

**Keep the ordinary summary.** At 10k both
promising variants solved 71.99% against
72.04%. Full adjustment found a correct answer
on 0.39% of requests where the ordinary solver
found nothing, and fixed a wrong answer on
0.39%. It lost a correct answer to a wrong one
on 0.73% and to no submission on 0.10%.

| Search | Ordinary | Full, change in points [paired 95%] | Direction, change in points [paired 95%] |
|---|---:|---:|---:|
| 10k | 72.04% | −0.05 [−0.59, +0.49] | −0.05 [−0.60, +0.49] |
| 50k | 75.11% | −0.15 [−0.69, +0.39] | −0.29 [−0.88, +0.29] |
| 200k | 77.30% | −0.19 [−0.68, +0.29] | +0.05 [−0.49, +0.58] |
| 200k, 4+ | 64.89% | −1.40 [−2.54, −0.29] | −1.12 [−2.34, 0.00] |

On 4+ at 200k, changing the direction alone
exchanged correct solutions for wrong answers on
1.54% and the reverse on 0.70%. Neither adjustment
reliably beat the scale or sign controls overall.
The largest reduction in executions was 4.62%
at 50k, for the direction adjustment. Skip
timing. A solver that can find a plausible path
still needs to learn when to prefer it.

Used the combined solver on excluded training
sources. Practice also rose from 20k to 100k
for the 200k limit. Recovered its ordinary
prices, submissions and charges. Froze all
programs before checking shown and hidden
examples, matched every archived grade. Intervals
paired by source, with no adjustment for
multiple comparisons. Registered in `1bd44a34`.
See `d28rk-frozen.json`, `d28rk-results.json`,
`launch/d28rkgrid.py`, `launch/d28rkscore.py`
and `launch/plot-pooling-live-search.py`.
2026-12-30 Pacific.

## Before transferring the adjustment to other learning problems

Test whether the **prediction** effect recurs on
[typed lists](learning-where-to-restart-search.md).
The learner sees equality and structural relations
on opaque values. A correct solution maps the
whole list as shown.

* Use the chronological paths of the learned
  inverse solver with conflict pruning after
  exploration. Use both goal sets, all archived
  orders at 256 calls. Check update hashes and
  replay all paths. At each update, fit on
  earlier successful paths and predict only the
  next batch's action counts on successes. No
  hindsight about which actions would lead to
  alternative answers. Group the orders by input
  source for paired intervals. Report 4+ separately.
* Replace only the mean of the per-example
  descriptors as above, using a = 0.1. Leave the
  types, cross-example features and spreads alone.
  Use the same mean and scale convention as the
  stack learner, estimated from the prefix.
  Try full and direction against the original
  features, norm alone and scrambled correlations.
  Test both the original online ridge predictor
  refit on those descriptors and the stack PCG fit
  with penalty 16. Changing normalization means
  keeping past feature rows for refitting. Measure
  how often rounded prices change.
* Expect a smaller prediction gain. Try live
  search only if the same adjustment on the same
  learner reduces action log loss by at least
  0.25% on both goal sets, with a positive
  reduction at 4+ on both, and beats both controls
  overall on each set. Prefer the original learner
  then full adjustment. A better price forecast
  alone cannot justify changing search. No new
  dev or test data. Prefix `d28rl`.
  2026-12-30 Pacific.

## The prediction gain depends on which learner uses it

![Forecasts on typed lists](../reports/learning-value-20261221/pooling-transfer.png)

**Stop changing the summary.** With full
adjustment and logistic fitting the first goal
set gave 0.12% less loss [−0.02%, +0.26%] and
the second 0.33% less [+0.18%, +0.49%]. On
4+ the reductions were 0.17% and 0.43%. That
fails the target on the first set, even though
24.53% and 23.75% of rounded prices changed.

On the original online learner the same change
increased loss by 0.06% and 0.13%. Changing
direction alone increased it by 0.11% and 0.20%.
Full adjustment improved on norm alone by 0.16%
and 0.29% with the logistic learner but by
less than 0.01% and −0.11% with the online one.
Verified the order, training and update hashes,
reconstructed the features and replayed all
successful paths. Paired 95% intervals resample
input roots across orders within a goal set.

A different comparison stands out. Even with
ordinary pooling the logistic fit reduced loss
by **8.64% and 7.92%** relative to the online
learner. These are forecasts of the online
learner's own future successes. Compare them
[learning from their own searches](learning-by-refitting-search-prices.md)
before attributing any benefit to keeping more
history. Registered in `06d27aa2`. See
`d28rl-results.json`, the forecasts listed
there, `launch/d28rlgrid.py` and
`launch/plot-pooling-transfer.py`.
2026-12-30 Pacific.
