# Can a learner use its own forecasts as new features?

## Before growing a hidden layer from search

**Try letting the action predictor invent
questions for itself.** If the predicted
log odds of a sorting operation go up, that
might change how to price several other
operations. A linear change to the predictor
could do nothing that its current features
cannot already express. Keep just the
positive part of each learned direction.
Choose which to retain by looking for errors
the new feature can explain across different
practice requests.

[Cascade correlation](https://www.cs.cmu.edu/~eugene/refs/f-curves/Fahlman-lebiere-90.pdf)
motivates making residual prediction a
criterion for adding a hidden unit. Here the
solver itself supplies the directions as
well as the labels. [Random expansion](traced-nonlinear-prices.md)
offered no clear benefit over linear expansion.
[Learning a basis](traced-learning-a-basis.md)
tested agreement between gradients on the
original observations.

* Start with the 100k verified one-pass PCG
  learner with 96 inventions. Freeze its
  standardized input X, fitted directions W
  and residuals R, the observed operation
  counts less the predicted counts at each
  program's length. Take the positive part
  of XW after dividing each column by its
  training standard deviation. Require a
  nonconstant direction with at least two
  occurrences of its operation in practice.
* Center each candidate column and subtract
  its linear prediction from X by ridge
  regression with penalty 16. Scale by its
  remaining standard deviation floored at
  0.25. For a resulting feature h score
  **the squared norm of the sum of hᵢRᵢ
  minus the sum of their squared norms**.
  This counts only agreement between updates
  from distinct requests. The original fit
  still saw both requests. No claim of
  independent estimation.
* Retain the 32 highest scores. Refit on
  original and new features jointly with
  the same prior, examples, optimizer and
  regularization. Fold any subtracted linear
  effect back into the output weights at
  inference. Compare scoring with self terms,
  choosing by action count, ranking equally
  many Gaussian directions by the same rule,
  and using the selected learned projections
  linearly instead of rectifying or removing
  their linear part. Also report leaving the
  linear part in after rectifying. Seed 0.
* Cross-fit on the usual excluded training
  sources. Predict operations in the fixed
  solver's verified programs, compressed
  in each fold's training vocabulary. Measure
  operation log loss, rounded price and
  changes on the longer problems. Verify
  the original fit and the folded calculation.
  Separately run training tune at 25k and
  100k using the 10% indexed reserve and
  the existing affine fit. Require ordinary
  grade replay. No dev or locked test.
* Expect improvements in prediction to be
  easier than improvements in solves. Take
  the primary learner to a live comparison
  on excluded sources for at least 1% lower
  held loss than the original, a gain over
  the Gaussian and linear controls, and at
  most 0.35 points mean solve loss on tune.
  Also advance for half a point of mean
  solve gain with better 4+ and no loss
  at 100k, beating both controls on average.
  Require improvement over including self
  terms for credit to agreement. A survivor
  must cover learning cost against longer
  search. Evidence prefix `d28hc` under
  `checkpoints/learning-value-20261221/` in
  the main checkout. 2026-12-29 Pacific.
