# Can a solver teach itself when to trust a cheap predictor?

## Before learning how to interpret a score

A cheap learner can remember how the answers
it found covary with the question. A unit of
association may deserve more attention when
it is negative, or when it points to a rare
action. Can the learner solve this problem
for **all actions together**? Each search
solution can teach both the original predictor
and a second rule for interpreting forecasts,
if we can remove its own contribution cheaply.

Try [stacked generalization](https://www.sciencedirect.com/science/article/pii/S0893608005800231)
with the [ridge deletion formula](https://arxiv.org/abs/2211.15128).
Start from the [streaming predictor](traced-stream-statistics.md).
Let Y hold action counts from verified
practice, n its column sums, a its row sums
and N the total. Center and scale X using
a as weights with the existing 0.25 scale
floor. Set G to the weighted Gram matrix of X
plus 0.05 N times the identity. With a free
intercept, write

    H = 𝟙𝟙ᵀ/N + X G⁻¹ Xᵀ
    Q = H Y
    S = (N Q − n) / (n + 16)

Here 𝟙 is the all-ones column. The usual
predictor adds half of S to log
smoothed frequencies. For a set of rows b,
the prediction from fitting without them is

    (I − Hbb diag(a_b))⁻¹ (Q_b − Hbb Y_b).

Keep the same feature scales and absolute ridge
penalty in this comparison. Update n and N too.
This excludes observations only from estimating
the action scores. The library and feature scales
still come from all **training** problems.

* Use the one-pass 100k practice, 96 inventions
  and identical action count targets. For each
  request predict its actions by removing its
  labels. Fit one multinomial log loss across
  all forecasts, with shared coefficients on
  the log prior, positive and negative parts of
  S and their signed log1p values. Give the
  coefficients unit quadratic penalty around
  the original rule. Freeze those coefficients
  and use all training labels to predict the
  next question. No task IDs at deployment.
* Compare removing the entire training source
  at once, skipping deletion, fitting the prior
  and a common linear slope only, the original
  moment rule and the PCG logistic fit. Confirm
  the full moment forecast against the public
  estimator, check deletions against explicit
  refits and verify the calibration gradient.
* On excluded training sources use the same
  [verified fixed search programs](traced-learning-from-activations.md)
  with each vocabulary as in that study. Check
  log loss by operation, including 4+, rounded
  prices, and forecasts for new inventions.
  Expect learning to help on log loss. Require
  at least 1% lower than the moment rule with
  at most 1% loss vs PCG, no 4+ loss vs the
  moment rule and lower loss than fitting
  without deletion for a live test. Prefer
  the simple common slope within 0.25% of
  the full calibration if it also qualifies.
  Group deletion is a check on dependence.
  Require an improvement over the simple slope
  for credit to the extra coefficients.
* This screen omits fitting and serving time.
  A useful procedure must pay those costs
  against both alternatives in later search.
  No dev or locked test. Evidence under
  `checkpoints/learning-value-20261221/` in
  the main checkout, prefix `d28he`.
  2026-12-29 Pacific.

## Removing the label recovers part of the gap

![Relative action loss with different calibration lessons](../reports/learning-value-20261221/calibrating-without-your-own-answer.png)

**A learner can reuse its own answers to
calibrate a prediction.** Removing one request
for its own calibration lesson reduced action
log loss by 3.01% [2.27%, 3.76%] compared to
the moment rule. Removing the whole source
group gave 3.10% [2.48%, 3.74%]. Keeping the
label throughout raised loss by 13.53%. A
single learned slope with a free prior weight
raised it by 0.02% [−0.12%, 0.16%].

* The primary rule reduced 4+ log loss
  by 1.49% and mean rounded price by 3.55%.
  On learned operations alone loss fell
  4.67%. Against the full PCG fit, overall
  log loss remained **3.16% higher** [2.29%,
  4.06%]. That misses the live screen.
  The learned coefficients gave more weight
  to the logarithm of positive evidence than
  to the raw difference in every exclusion.
  This is a forecast experiment. Search
  decisions and end-to-end time remain open.
* Matched the public estimate and archived
  PCG predictions. Compared deletions with
  explicit refits, the shared gradient with
  finite differences and the folded scores
  with the design matrix. The analysis first
  looked for the previous study's baseline
  name. Recomputed it from the frozen
  predictions with the chosen reference first.
  Intervals resample by training source.
* Registration `5cc1e460`. See
  `d28he-frozen.json`, `d28he-results.json`,
  `launch/d28hecal.py`, `launch/d28hegrid.py`
  and `launch/d28hefix.py`. 2026-12-29 Pacific.

## Before estimating how much information each action has

The fast predictor uses the same direction
of shrinkage in feature space for all actions.
A rare operation might need stronger shrinkage
in every direction except the most common.
Try the [quadratic approximation](traced-learning-a-basis.md#before-learning-a-soft-preference-for-useful-directions)
to the first step of logistic regression.
For smoothed operation frequency pⱼ the
association is now

    Sⱼ = X (pⱼ Xᵀ diag(a) X + 16 I)⁻¹ Xᵀ Yⱼ

with X centered by operation mass. Use a free
intercept for the underlying ridge predictor.
Recompute both p and the weighted center after
each deletion, keeping the original feature
scales fixed. To get the calibration data
cheaply, diagonalize the Gram matrix once.
Group requests by number of charged operations.
All actions absent from the deleted request
then have known ridge penalties throughout that
group. Update the remaining entries individually.
Use the previous deletion formula with the
appropriate diagonal of H for each operation.

* Keep the verified data, controls, held programs
  and calibration features unchanged. Check
  against direct fits with the appropriate
  penalties, including actions whose only
  occurrence was removed, longer labels, no
  actions charged and repeated identical inputs.
  Report the uncalibrated quadratic step with
  multiplier 0.5 and 1. Also try the common
  slope and fitting without deletion.
* Predict lower held action loss than calibrating
  the shared covariance. Take this to a solve
  comparison if overall loss reaches within
  1% of PCG, beats the original moment rule by
  at least 1% and improves on the last calibration
  on 4+. Require beating the fit without deletion
  for credit to calibration by deletion. Prefer
  the simplest qualifying rule within 0.25% of
  the best, fixed before common before nonlinear.
  No dev or locked test. Prefix `d28hf`.
  2026-12-29 Pacific.

## Accounting for action frequency closes little of the gap

![Per-action curvature in place of a common covariance](../reports/learning-value-20261221/shrinking-by-action-frequency.png)

**Keep the full logistic fit.** After
calibrating the first quadratic step by
removing each request's own label, action
log loss exceeded the full fit by 2.99%
[2.41%, 3.59%], down from 3.16% for
shared shrinkage. The remaining gap
on learned operations fell from 3.39%
to 2.36%. On 4+ it fell from 3.65% to
2.82%. Mean rounded price was 2.56%
above the full fit.

* A half step without calibration gave
  5.75% excess log loss, a unit step
  24.08%. Fitting one slope and the prior
  weight gave 5.83%. Using each request's
  own labels while fitting the nonlinear
  rule gave 13.27%. The benefit of leaving
  them out survives this change in the fast
  model. No variant met the live target.
* The comparison used the fixed predictor
  inputs, verifying the original gradient
  equation and directly refitting selected
  scores on excluded-source training data.
  Tested every removed request and action
  on synthetic data with repeated inputs,
  identical features, unused operations,
  unique occurrences and empty labels.
  All checks passed. Intervals resample by
  source conditional on those fits. No timing,
  dev or test.
* Registration `469e52f0`. Evidence in
  `d28hf-frozen.json`, `d28hf-results.json`,
  `launch/d28hfridge.py`, `launch/d28hfgrid.py`
  and `launch/d28hecal.py`. 2026-12-29 Pacific.
