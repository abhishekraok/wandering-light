# Should predictions over many requests recover the usage that taught them?

## Before balancing the forecast

A learner sees a stream of solutions. It
counts actions, then learns which questions
favour each action. With a fixed log frequency
as the intercept, adding even a centered
conditional score can make an action more
common on average. This changes the cost
of **every** use during search. Can we
keep the specialization while spending only
the probability mass justified by past calls?

Use [matrix scaling](https://arxiv.org/abs/1609.06349)
on predictions for the learner's own practice.
An [earlier application](learning-to-replay-search-decisions.md#before-hiding-a-family-of-policies)
balanced competing answers to the same
question across policies. Here adjust a
single policy across questions before any
new search. It uses no second teacher or
additional features at inference.

* Use the same learned functions, price
  weights and stopping rule as the 100k
  verified practice fits on the training
  complements. Reconstruct them. For each
  compressed solution i, let m_i be the
  number of predicted actions, excluding
  input reads. Normalize these weights to
  sum to one. Let p be the learner's stored
  add-one frequency distribution. Compute
  q by averaging the conditional predictions
  with weights m. Add log(p/q) to the
  action intercepts and repeat to agreement.
  Check the marginals and invariance with
  constant predictions. Keep total probability
  one on each request. This preserves the odds
  ratio between any two actions across any
  two requests.
* Compare to no change, one update, half the
  final adjustment, going the opposite way
  and a permutation of the final adjustments
  within argument signatures and support
  bands (zero, one, 2–3, 4–7, and so on,
  seed 0). Also match the mean entropy of
  the primary method by globally scaling
  the original logits. Hold the learned
  functions fixed. No new deployment data
  during fitting.
* Measure the distance between p and q in
  total variation. Score the same independent
  verified first solutions from excluded
  sources, compressed with the corresponding
  training vocabulary. Pool log loss per
  action. Compare programs by source,
  reporting relative loss and change in
  geometric action probability. Check ordinary
  scores and rounded prices separately.
  Expect a reduction in loss of 0.25% or
  more and a gain in most folds. A reversal
  favours leaving the existing intercepts.
* If the discrepancy exceeds 2% on average,
  test actual search at 10k and 175k even
  if the prediction diagnostic fails.
  Prediction and search have disagreed
  [before](traced-pairing-evidence.md#predicting-the-actions-better-did-not-improve-search).
  Require a gain of 0.5 points at one limit
  with no loss at the other, no increase in
  wrong answers above 0.2 points and no
  increase in executions above 2%, or a
  5% execution saving at both with no lost
  accuracy. Check any winner against entropy
  and permutation controls and on fixed
  training tune requests under multiple fits.
  New training and timing are unpaid until
  explicitly compared. No dev or test.
  Prefix `d28wk`, 2026-12-30 Pacific.

## Matching practice frequencies makes unseen programs less likely

![Action calibration and search](../reports/learning-value-20261221/balancing-action-prices.png)

**Keep the original intercepts.** The learner
had a 7.64% mismatch in total variation between
its forecast and smoothed action counts on
its own solutions. Removing the mismatch
increased log loss on independent solutions
by 0.36% [+0.10%, +0.62%]. Geometric mean
probability fell 1.29% [0.37%, 2.18%]. The
mean posted price rose 0.19% [−0.13%, +0.52%].
Prediction loss increased in every fold.

| Change | Mass to move | Log loss | Solved 10k | Solved 175k | 4+ at 175k | Wrong 175k | Executions 175k |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 7.64% | — | 73.16% | 77.20% | 64.61% | 18.27% | — |
| Match exactly | 0.00% | +0.36% | 73.02% | 76.91% | 63.76% | 18.56% | +2.34% |
| Adjust once | 0.68% | +0.34% | 72.92% | 76.91% | 63.62% | 18.46% | +1.95% |
| Half adjustment | 4.21% | −0.06% | 73.26% | 77.25% | 64.47% | 18.27% | +0.59% |
| Reverse | 13.15% | +1.02% | 73.02% | 77.20% | 64.33% | 18.22% | −0.76% |
| Shuffle | 4.31% | +0.65% | 73.06% | 77.06% | 64.04% | 18.41% | +2.28% |
| Match entropy | 5.55% | +0.31% | 73.36% | 77.16% | 64.19% | 18.22% | −0.38% |

* Exact matching changed solves by −0.15
  points [−0.64, +0.34] at 10k and −0.29
  [−0.85, +0.25] at 175k. No rule passed
  the accuracy or execution screen. Actions
  in old verified solutions need not have
  the frequency a search should give them
  on new questions.
* Verified original fits, stopping rules,
  row and column sums, odds ratios, unchanged
  predictions on a constant model, expansion
  of compressed programs and every rounded
  price on the independent solutions. The
  ordinary runs reproduced prior programs,
  work and grades. Replayed each distinct
  submission on each question after freezing
  the comparison. Source-paired 95% intervals.
  No timing, tune, dev or locked test.
  Registration `f93d7b85`, 2026-12-30 Pacific.

See `d28wk-predictions.json`, `d28wk-predictive.json`,
`d28wk-frozen.json` and `d28wk-results.json`
in `checkpoints/learning-value-20261221/`.
Under `launch/` see `d28wkgrid.py`, `d28wkpred.py`
and `d28wkscore.py`.
