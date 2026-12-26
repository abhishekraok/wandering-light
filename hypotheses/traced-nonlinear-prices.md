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
