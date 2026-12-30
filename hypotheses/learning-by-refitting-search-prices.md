# When is it worth remembering the questions?

## Before comparing prediction with live learning on typed lists

The [prediction comparison](learning-from-what-examples-share.md#the-prediction-gain-depends-on-which-learner-uses-it)
on typed lists showed a gap of about 8% in
action log loss between a logistic fit and an
online ridge predictor. Both are linear in
the same ordinary features. Fitting a logistic
model needs access to the earlier requests to
normalize its predictions. The online learner
can throw them away after updating its sums.
Will remembering requests pay in live search?

* Use the [typed learner](../experiments/typed_prices.py)
  with learned inverse proposals and conflict
  pruning after the first 12.5%. Try both goal
  sets with the first archived order at 256
  calls. Keep the common exploration. At each
  doubling refit each method only on its own
  earlier solutions. Check the online learner
  against the original archive and independently
  replay every solution. Use the same forward
  depth guard as in the [local choice comparison](action-prices-and-available-choices.md)
  throughout and check whether it changes baseline
  outcomes. Group by original input for paired
  95% intervals. No traced dev or test.
* Compare the original online learner to
  [logistic regression](../experiments/price_fit.py)
  using the same penalty 16 and 40 PCG updates
  as on stack. Include a fit using the online
  learner's center and scale. Try doubling just
  the online learner's conditional correction.
  Finally try a single exact Newton step from
  the prior, with the same online coordinates
  and penalty 16, at full and half strength. It
  needs only the existing running totals. Verify
  its gradient equation against the labels.
  Compare all methods on the same original
  learner's solutions as well as live.
* Expect the full refit to buy at least a point
  overall on both streams, increasing solve at
  4+ and beating both simple controls. Test any
  variant with at least that overall gain, a
  positive lower bound on each stream and no
  drop at 4+ for the cost of learning and search
  together across all orders. Prefer a method
  using running totals within 0.25 points on
  each goal set. Relative to full fitting,
  measure how much the simple methods recover
  in predictions and live results. Record
  memory for training separately. Prefix
  `d28rm` in `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.

## Better forecasts and fewer solutions on both streams

![Comparing forecasts and live learning](../reports/learning-value-20261221/predicting-more-solving-less.png)

**Keep the online predictor on typed lists.**
In the first order, on the original goal set,
the full logistic fit cut loss by 9.51% but
solve fell from 43.14% to 41.76%, a loss of 1.38
points [0.59, 2.18]. With changed goals, loss
fell by 7.90% but solve went from 42.39% to
40.80%, down 1.60 [0.74, 2.50]. At 4+ the losses
were 0.76 and 1.00 points. Paired 95% intervals
group by original input. The inputs are shared
between the goal sets. No timing claim.

* Using the online coordinates in the logistic
  fit still lost 1.17 and 1.54 points. Doubling
  the original learner's conditional correction
  gave +0.37 and −0.27. Half a Newton step
  recovered 28.67% and 31.54% of the reduction
  in prediction loss but still lost 0.37 and
  0.53 points live. A full Newton step made
  both forecasts and solves worse.
* At the last update, keeping the logistic
  learner's past feature rows, with paths and
  offsets as 32-bit indices, takes 140.85% and
  143.06% of the online learner's totals. Both
  estimates exclude temporary workspace and
  the policy. All fits used float64. In the
  comparison code the running totals were
  reconstructed from stored data to allow
  direct checks against labels.
* The depth guard blocked further work on
  0.48% and 3.19% of requests for the online
  solver. It changed call counts for 0.00%
  and 0.05% but preserved all ordinary paths,
  updates and outcomes. Checked the Newton
  equation directly, reproduced the previous
  fixed-history losses, counted calls at
  execution, froze decisions and independently
  replayed every solution.
* Registered in `1004def6`. See `d28rm-frozen.json`,
  `d28rm-results.json`, `launch/d28rmcore.py`,
  `launch/d28rmgrid.py`, `launch/d28rmscore.py`
  and `launch/plot-predicting-more-solving-less.py`.
  2026-12-30 Pacific.

## Before separating what the forecast improves from what search needs

There are two reasons a better predictor on the
same labels could give fewer solutions. It could
change its own later training data, or it could
improve predictions of something the solver hardly
needs. For example, the solver knows which
operations apply to the current type, whereas the
forecast has to learn that.

* First hold experience fixed. Refit the logistic
  predictor on the original online learner's
  prefixes and use it in search on the next batch.
  Repeat with both methods on prefixes from the
  logistic learner. Include the original exploration,
  use the same depth guard and reproduce both live
  trajectories and charges. Use the same goal sets,
  order and budget. Measure the effect of switching
  data and switching fit by averaging each effect
  over the two settings of the other. They sum
  exactly to the observed live effect.
* Then on online experience only, split a forecast
  into probability of a group and probability of
  an action within that group. Exchange each part
  of the logistic and online predictions. Keep
  the usual rounding, clipping and search. First
  group by the type an action needs, then by the
  type it produces or both. Compare a fixed random
  permutation of membership at each grouping
  (seed 0). This differs from [renormalizing one
  forecast](action-prices-and-available-choices.md).
  No mass can be created or lost. Reconstruct the
  initial predictors as a check. Report each part's
  share of the loss reduction on original future
  successes and the average effect of replacing
  that part in search. Also split predictions
  by effort used in the original search.
* Predict that changing the fit at fixed data
  explains over half the solve loss on both goal
  sets. If at least 75% of the log loss benefit
  is from predicting the input type and the
  within-type predictions contribute less than a
  quarter of the solve loss on both streams,
  test learning the choices separately. Require
  a smaller share of the forecast gain from random
  groups on each set. Otherwise use the diagnosed
  source of error to reconsider the objective.
  This is diagnostic. No dev or test.
  Prefix `d28rn`. 2026-12-30 Pacific.
