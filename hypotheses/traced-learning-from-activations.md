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

## More accurate search at the longer limit despite worse action predictions

![Changes in action loss on excluded training sources and solves on training tune](../reports/learning-value-20261221/forecasts-as-features.png)

**The primary feature rule misses both
screens.** Against 75.95% and 76.63% on
training tune, solves reached 74.91% and
78.01%. The changes were −1.03 points
[−2.93, 0.68] at 25k and +1.37 [−0.36, 3.36]
at 100k. The mean improvement of 0.17 points
also trails repeating the projections linearly.
The longer search gained on 4+ and made fewer
mistakes, from 18.56% to 17.87%.

* On excluded sources, action log loss
  **rose 2.16%** [1.61%, 2.72%] on the
  verified fixed solver programs. The mean
  rounded price per operation rose 2.47%.
  Including each request's own contribution
  gave 2.26% more loss. Random directions
  gave 3.11% more. The linear control
  changed loss by +0.14% [−0.10%, 0.39%].
  No strong evidence here for agreement.
* A secondary variant keeps the same selected
  features without subtracting their linear
  predictions. Its solve gains averaged
  **0.86 points** with improvements at both
  budgets. Action loss still rose by 0.59%
  [0.21%, 0.97%]. Investigate this simpler
  representation separately. All intervals
  resample source groups. They omit method
  selection and refitting uncertainty.
* Verified each original fit, the calculation
  of agreement on small blocks and the equality
  of folded and explicit logits on training
  and excluded requests. Restored the earlier
  full search at 100k. All submissions passed
  independent grade replay. Registration
  `4a9dda22`. See `d28hc-features.json`,
  `d28hc-frozen.json`, `d28hc-results.json`,
  `launch/d28hcgrid.py`, `launch/d28hcfit.py`,
  `launch/d28hclayer.py`, `launch/d28hcscore.py`,
  `launch/d28hcentry.py` and `launch/d28hc.sh`.
  2026-12-29 Pacific.

## Before testing the simpler representation on excluded sources

Can the entire positive part help on new
problems? The earlier linear control repeats
a standardized direction. Keeping its positive
part changes the scale as well as the shape.
Test a linear replacement with the same
least-squares projection onto the original
inputs. This directly controls for the part
of the learned feature that the earlier
primary rule removed. Use the same ridge
penalty 16 for that projection.

* Freeze the positive features with their
  linear parts as the new primary. Compare
  the original, the standardized linear
  directions, the projection alone, the
  earlier primary residual and the positive
  part from the random pool without removing
  the linear part. Train the last two new
  controls on the same practice sources as the
  earlier models, holding the action labels
  fixed. Keep the new features at the positive
  part's original scale for projection alone.
* Run 25k and 100k on the existing excluded
  training groups with the same indexed
  reserve, affine fit, search prices and
  grade replay. Reproduce the original 100k
  deployment. These sources have already
  supplied the prediction readout. No training
  on a scored source within its fold. No dev
  or locked test.
* Expect less than the earlier 0.86 points
  on tune. For a comparison with actual
  fitting costs require at least 0.25 points
  of mean solve gain over the original,
  improved 4+ on average, no loss at 100k,
  at most 0.50 points extra wrong on average
  and a lead in mean solves over the linear
  and random controls for credit to learning
  a nonlinear feature. If a linear alternative
  passes the same absolute controls and ties
  or beats the primary, prefer it for costing.
  A failure of both ends this trial.
  Prefix `d28hd`. 2026-12-29 Pacific.

## Keeping the linear part loses the tune advantage

![Matched search limits with different feature maps on excluded sources](../reports/learning-value-20261221/positive-features-on-new-sources.png)

**Leave the original representation in place.**
With the positive part of the learned directions,
solves fell from 75.40% to 75.16% at 25k,
a change of −0.24 points [−0.67, 0.15].
At 100k the change from 76.86% to 76.57%
was −0.29 [−0.78, 0.20]. Averaging budgets,
4+ lost 0.77 points and wrong rose by 0.27.
The gain of 0.86 points on training tune
became a loss of 0.27 on these sources.

The direct feature still led the random
directions and removing its linear part at
both budgets. Repeating directions linearly
and using only their ridge projection lost
0.32 and 0.37 points versus the original
on average. No alternative qualified for a
timing test.

* The comparison reused frozen models wherever
  possible and reproduced the previous 100k
  baseline decisions on each training exclusion.
  Checked normal equations and folding for
  the projection, training and excluded logits
  for the random control, independent grading
  for all. Intervals pair by source. No dev or
  locked test. Registration `98ad9a95`.
  `d28hd-models.json`, `d28hd-frozen.json`,
  `d28hd-results.json`, `launch/d28hdctrl.py`,
  `launch/d28hdgrid.py`, `launch/d28hdscore.py`.
  2026-12-29 Pacific.
