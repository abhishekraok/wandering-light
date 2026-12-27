# Do interactions between observations help a one-pass learner?

## Before extending the feature map, 2026-12-26 Pacific

[Keeping sums](traced-stream-statistics.md) lets us fit
a conditional search policy without retaining examples.
A pattern such as "inputs of a certain shape AND outputs
shorter than usual" might predict the answer even when
neither signal suffices by itself. Can a learner pick
this up through a **fixed** nonlinear map? This takes
the random nonlinear expansion from
[RanPAC](https://arxiv.org/abs/2307.02251)
to action frequencies. No learned encoder, calibrated
inputs or labels from outside the search.

* For each observation x of width d, draw a fixed d by
  2d Gaussian matrix G with entry variance 1/d. Append
  the positive part of xG to x. As controls, append
  xG itself, append its entrywise square, or leave x
  unchanged. Linear expansion offers the same dimensions
  and extra directions for the regularizer. Squaring
  gives only pairwise products in the extra features.
  All learners use the same ridge rule, per-coordinate
  scaling, candidate counters and library budget. No
  expansion on the equal-price cold start. Use standard
  task features first.
* Refit on the visible pairs and ungraded submissions of
  [the 25k learner](traced-practice-horizon.md#functions-help-a-learner-trained-from-requests-alone-on-dev)
  in order zero. Preserve all intermediate choices and
  expansions of learned functions. Use the observations
  once in arrival order. Check the original weights
  exactly and require every recomputed definition and
  count to agree. This screens the representation for
  frozen search. Replay overhead does not measure the
  cost of actually learning online.
* Use projection seeds zero through two on **tune**
  at 10k and 100k with the same learned joins, lifting,
  cache and delayed evaluation as that study. Average
  both caps equally. Check independent grading. Predict
  a gain of half a point vs the unextended learner
  for the positive part, and an advantage over linear
  expansion. Check 4+, wrong answers, training state,
  fit, CPU and elapsed. Report paired 95% intervals
  resampling source groups across all seeds together.
* Take positive part, then square if positive part
  fails, into an actual one-pass practice run on
  excluded training sources only if the improvement
  is at least half a point on average, nonnegative
  at both limits, positive on 4+, positive against
  linear expansion and improves over the original
  on average with at least two of the draws. Require
  a positive paired lower bound vs a cheaper base
  model given extra search to cover practice plus
  deployment on CPU and elapsed. Also measure the
  extra state. No dev or locked test. Evidence prefix
  `nf` under `checkpoints/learning-value-20261221/`.

## Linear expansion matches the nonlinear map

**Keep the ordinary fit.** Adding the positive part of
random projections gained 0.34 points [−0.55, 1.31] on
tune, compared with +0.46 [−0.41, 1.55] from keeping
the same projections linear. At 100k the positive part
lost 0.11 points. Squaring did worse.

| Features | 10k | 100k | Average 4+ | Average wrong | Change vs linear expansion, points (95%) |
|---|---:|---:|---:|---:|---:|
| Original | 67.70% | 72.16% | 56.64% | 20.10% | |
| Plus linear | 68.61% | 72.16% | 56.34% | 19.70% | |
| Plus positive part | 68.50% | 72.05% | 57.23% | 19.70% | −0.11 [−0.82, 0.57] |
| Plus square | 68.16% | 71.25% | 57.37% | 20.50% | −0.69 [−2.30, 0.82] |

* Positive part gained 0.34, −0.17 and 0.86 points on
  average across caps in the respective draws. Squaring
  lost 0.23 [−1.50, 1.15] overall. Neither qualifies for
  live learning. Intervals keep the seeds and both budgets
  together within a source.
* Each expansion increased final numeric state by 282.93%.
  Rebuilding with positive part took 2.47 CPU seconds and
  2.54 elapsed vs 1.34 and 1.39 for the ordinary replay.
  At 10k the corresponding median deployment costs were
  5.40 and 1.08 vs 5.37 and 1.06 seconds. At 100k they
  were 12.89 and 2.19 vs 13.87 and 2.24. These costs
  exclude practice search. The common trajectories,
  definitions, weights on the original model, repeated
  original searches and independent grades checked.
  See `launch/nfit.py`, `launch/nfmodel.py`,
  `launch/nfgrid.py`, `feature-interactions.log` and
  `nf-results.json`. 2026-12-26 Pacific.
