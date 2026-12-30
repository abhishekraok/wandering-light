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
