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

## What the forecast got right and the search got wrong

![Swap histories and split forecast gains](../reports/learning-value-20261221/swap-search-history.png)

**Changing the fit explains most of the loss.**
Switching to the logistic predictor on online
history lost 1.33 points on original goals and
1.49 on changed goals. On logistic history it
lost 1.17 and 1.12. Averaging the effects of
changing fit in each history and changing
history under each fit accounts for the live
differences exactly before rounding. The history
effect was −0.13 [−0.51, +0.27] and −0.29
[−0.80, +0.21]. Intervals are paired 95% by
input, conditional on the fits.

**Most of the gain in log loss came from
predicting the argument type.** Replacing
predictions for individual operations, conditional
on both argument and result types, actually made
the forecast worse. That effect is expressed as
a negative share of the net improvement.

| Split on online history | Share of forecast gain from groups | Solve effect of group mass, points | Solve effect within groups, points |
|---|---:|---:|---:|
| Input | 87.54%, 91.59% | −0.59, −0.85 | −0.74, −0.64 |
| Output | 72.89%, 77.99% | −0.16, −0.43 | −1.17, −1.06 |
| Both | 115.02%, 119.42% | −0.61, −0.72 | −0.72, −0.77 |
| Shuffled input groups | 21.87%, 19.61% | −0.43, −0.24 | −0.90, −1.25 |
| Shuffled joint groups | 63.46%, 57.19% | −1.09, −0.90 | −0.24, −0.59 |

Each pair lists original then changed goals.
Replacements use the same averaging convention
as for changing the fit. The last two columns
sum to the effect of changing fit on online
history, up to rounding. Both parts hurt. The
within-input part costs well over a quarter
of the solve loss on each set, so skip training
a separate predictor for it. Predicting argument
types across a program is still nontrivial. The
queue knows which calls are available at a
given state, but the distribution of states it
will reach depends on these very prices.

The gain in forecasting extended even to
successes using more than half the allowance,
which account for 56.61% and 60.07% of the
gain. It cannot all be credited to easy cases.
Checked decomposition, normalization, forecasts,
all original prices via their models, paths and
charges. Replayed submissions and measured on
both fixed histories. First order only, no
timings. Registered in `5cf7b8eb`. See
`d28rn-frozen.json`, `d28rn-results.json`,
`launch/d28rngrid.py`, `launch/d28rnscore.py`
and `launch/plot-swap-search-history.py`.
2026-12-30 Pacific.

## Before checking which decisions matter in expression search

Does a similar reversal hold for stack programs?
The logistic fit is the current stack policy. The
searcher again enforces argument types. This time
it must also decide when to use leaves, unary and
binary calls. Their competition affects the size
of the search even among programs with the same
result type. The [earlier ridge comparison](traced-sampling-deep-practice.md#the-policy-improves-slightly-and-longer-solves-slip)
changed an intermediate learner. Change the
final learner alone here.

* Keep the [combined solver and limits](learning-from-what-examples-share.md#before-using-the-summary-during-search)
  on excluded sources. Fit running totals on
  exactly the verified compressed solutions used
  by the logistic predictor. Keep its prior,
  learned language and early answer model.
  Compare both predictors and their equal
  geometric mean, normalized before rounding.
  Swap group mass and within-group probabilities
  on the original requests and all proposed
  subquestions, as in the typed experiment.
  Group by required arguments first, then by
  arity. Include a permutation of each grouping
  with seed 0. Use the same clipping. Check
  ordinary decisions, charges and grades, plus
  reconstruction of losses and normalization.
* Only after freezing decisions, evaluate forecasts
  on successful **practice** paths of held-out
  sources, from the same untrained search on
  another split with the same practice allowance.
  Encode them in the training complement's
  language. Report log loss for groups and
  within groups. Report solves and work on all
  requests. Pair by source.
* Expect the type split to account for less of
  the forecast gain on stack than on typed lists.
  Predict that keeping logistic prices for
  choices within an argument group and using
  running totals for the groups will help at
  low compute. Time a rule gaining 0.50 points
  or more at any limit with a positive paired
  95% lower bound and a 4+ improvement, and
  no loss exceeding 0.25 points elsewhere.
  Also time a rule saving at least 10% of
  executions with equal or better solve and
  the same loss tolerance. Prefer pure running
  totals then equal blending for similar
  results. Require beating the permuted control
  to credit types. No dev or test. Prefix
  `d28ro`. 2026-12-30 Pacific.

## The logistic fit still works well on stack programs

![Grouped forecasts and live outcomes](../reports/learning-value-20261221/forecast-groups-on-stack.png)

**Keep the logistic learner.** Its forecasts
improved even within a set of calls taking the
same arguments. Running totals alone lost
0.19, 0.44 and 0.10 solve points at 10k, 50k
and 200k. At 4+ the losses were 1.26, 0.84
and 1.26 points. All these solve intervals
include zero. Executions increased by 2.94%,
5.25% and 8.83%.

| Prediction on earlier verified paths | 20k practice | 100k practice |
|---|---:|---:|
| Log loss reduction over running totals | 5.88% [4.86%, 6.87%] | 6.09% [5.08%, 7.08%] |
| Share from predicting input types | 66.66% | 68.56% |
| Share from shuffled type groups | 8.61% | 16.73% |
| Share from predicting argument count | 9.26% | 15.31% |
| Share from shuffled count groups | 5.99% | 7.37% |

* Running totals for type groups with the
  logistic fit within them gave +0.44, +0.10
  and −0.15 solve points. Its 10k lead over
  random grouping was 0.63 [−0.15, +1.41].
  The geometric mean of the two predictors
  gave +0.58 [−0.15, +1.33], 0.00
  [−0.68, +0.68] and +0.44 [−0.20, +1.09]
  against logistic alone. The 4+ change for
  the last comparison was −0.84 [−2.12, +0.43].
  No variant qualified for timing.
* Reproduced submissions, grades and charges
  of the ordinary solver, confirmed both
  independent copies of held-source practice
  decisions from overlapping training files,
  checked forecast decompositions and used
  the library of the training complement for
  all recodings. All forecasts were checked
  after the decisions were fixed. Intervals
  are paired 95% by source. No dev or test.
  Registered in `30f38761`. See `d28ro-frozen.json`,
  `d28ro-results.json`, `launch/d28rogrid.py`,
  `launch/d28roscore.py` and
  `launch/plot-forecast-groups-on-stack.py`.
  2026-12-30 Pacific.
