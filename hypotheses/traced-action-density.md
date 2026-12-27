# Can a learner consolidate search experience without replaying it?

## Before comparing action distributions, 2026-12-26 Pacific

The [stream learner](traced-stream-statistics.md) remembers
counts, sums of question features per action and the spread
of those features over all primitive calls. Can a different
readout turn those statistics into a better policy, matching
a fit that stores every old input? Focus on the *same*
experience, including incorrect answers. No new searches
for training and no changes to which functions were learned.

Think of an operation as predicting a distribution of
requests on which it will be useful. To generalize from its
observations, start from P, the background distribution of
requests, and tilt toward those observations. This connects
[density ratio estimation](https://proceedings.neurips.cc/paper/2007/file/be83ab3ecd0db773eb2dc1b0a17836a1-Paper.pdf)
with [streaming linear discriminants](https://arxiv.org/abs/1909.01520).
Here functions can overlap and both the action set and its
positive examples come from the learner's own work.

For standardized request features x, let n be the observed
count of one action and m its sum of x. Use one background
pseudo-observation and the existing batch fit's penalty 16.
Fit each column w by minimizing

    (n + 1) log E_P exp(xᵀw) − mᵀw + 8 ‖w‖².

Its score is the original log frequency plus xᵀw minus
the log expectation. In the background distribution the
multiplicative correction averages to one **before**
normalizing across actions. Increasing the score sharply for some requests
requires reducing the score elsewhere.

* Weight P by occurrences of primitive actions. Use
  the existing centering, scales, covariance C and
  primitive or learned-function counts from the final
  table. Primary approximation is a Gaussian with
  that covariance. Then the log expectation is
  ½ wᵀCw and w solves ((n + 1) C + 16 I) w = m.
  A single eigendecomposition covers all actions.
  No retained examples required.
* Contrast with the real empirical P, retaining request
  features with multiplicity weights and fitting with
  a quasi-Newton optimizer. Compare also with diagonal
  covariance, the original estimator, the Gaussian fit
  without the normalizing offset, and the offset alone
  on the original fit. Keep the original architecture
  and deployment code unchanged.
* Reconstruct the ungraded [25k practice histories](traced-practice-horizon.md#practice-without-any-solution-metadata-beats-longer-search)
  for the three training orders. Verify every update
  before changing the final estimate. Use all of tune
  with 10k and 100k deployment, 10% learned joins,
  lazy search, caching and lifting. Regrade. Compare
  mean solve over both caps, 4+, errors, fitting
  time, stored state and deployment costs. Group all
  orders and both limits when resampling generating
  programs. No fitting on tune or dev.
* Predict the Gaussian readout improves by half a point
  over the current learner and comes within half a
  point of empirical replay. Advance to fresh comparisons
  on excluded training groups if the Gaussian result
  gains at least half a point, positive on 4+, with
  no loss at either cap and gains in most orders.
  Also advance for at least 10% less deployment CPU
  and elapsed and equal or higher solve at both caps.
  Use the same rule for empirical replay if Gaussian
  fails. Attribute improvement to the combination only
  with gains over changing the weights or offset alone.
* For a survivor include practice, discovery and any
  extra fitting cost. Give the cheaper control extra
  attempts in 5%, 10%, 25%, 50%, 100% and doubled
  increments until covering both clocks. Require a
  positive paired 95% lower bound on the advantage
  and improved 4+ before considering dev. Keep the
  locked test closed. Prefix `tilt` under
  `checkpoints/learning-value-20261221/`.

## The Gaussian readout loses on tune

The original model wins over the proposed approximation
in every order at both budgets. Retaining all question
features yields a more interesting trade. It helps at
10k and on 4+, but its overall gain at the short limit
disappears at 100k. Neither alternative passes.

| Fit from the same ungraded practice | 10k | 100k | Mean 4+ | Mean wrong |
| --- | ---: | ---: | ---: | ---: |
| Original | 67.93% | 72.51% | 57.08% | 19.42% |
| Gaussian | 67.12% | 71.71% | 57.52% | 20.27% |
| Gaussian without offset | 67.01% | 71.25% | 56.78% | 19.99% |
| Offset on original | 68.27% | 72.16% | 57.37% | 19.42% |
| Diagonal covariance | 55.44% | 65.41% | 45.43% | 21.88% |
| Empirical replay | 68.50% | 72.05% | 60.03% | 19.87% |

* Mean effect over caps vs original is −0.80 points
  [−2.74, 0.98] for Gaussian, +0.06 [−1.33, 1.35] for
  empirical. The replay gain at 4+ is +2.95 [0.45, 5.46].
  This is secondary on tune. The much larger loss with
  diagonal covariance cautions against treating redundant
  signals as independent. CPU and elapsed did not improve
  by 10% at both budgets for either full model.
* All original updates and final arrays reproduce. Every
  deployment was regraded. **All replay optimizations hit
  the step limit.** Maximum scaled gradients range from
  0.0016 to 0.0026. Before drawing conclusions about
  convergence, repeat the same comparison with the same
  stopping criterion, allowing 1024 iterations instead
  of 80. Check changes to programs, solves, the 4+ effect
  and numerical storage. This is a precision check. Keep
  the decision rule, histories and search limits fixed.

See `launch/{tiltfit.py,tiltfit_test.py,tiltgrid.py}`,
`tilt-results.json` and `tilt0-replay.json` through
`tilt2-replay.json`. No dev or locked test.

## Tighter optimization changes work slightly and no submissions

All fits reached the stopping tolerance before the new
limit. The largest absolute unscaled gradient is below
0.00000024. Every program and solve decision agrees
with the shorter optimization at both caps. For the
empirical fit 99.89% of attempt counts match at 10k
and 99.54% at 100k. The 4+ improvement and the small
mean effect are unchanged. Stop before testing on fresh
groups.

Keeping the feature bank increases the combined numerical
training state across orders by 116.81% with no change
in compiled model size. Median reconstruction and fitting
take 4.98 CPU seconds and 5.10 elapsed vs 1.35 and 1.40
for the original readout. This excludes collecting the
paths, which are shared. Evidence `launch/{tilttight.py,tightgrid.py}`,
`tight-results.json` and `tight0-replay.json` through
`tight2-replay.json`. 2026-12-26 Pacific.
