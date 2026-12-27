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
