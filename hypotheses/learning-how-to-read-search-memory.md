# Can a learner recognize a useful past problem?

## Before learning which differences between requests matter

The [earlier memory](traced-episodic-memory.md#memory-compared-with-the-global-fit)
looked for similar requests using a fixed distance
or the global learner's predictions. Instead,
hide each successful program in turn and learn
a distance that makes the others good teachers of
its operations. [Neighbourhood components analysis](https://papers.nips.cc/paper/2004/file/42fe880812925e520249e808937738d2-Paper.pdf)
learns a metric for stochastic neighbor selection.
Here each solution predicts a distribution over
operations, and different solutions to different
problems can agree on individual steps.

* Use the current 100k practice and 96 inventions.
  Store standardized request features and relative
  operation counts in compressed verified programs,
  omitting input reads. Skip rows with no operations.
  Consider the nearest 64 other keys by squared
  Euclidean distance, breaking ties in archive
  order. Within this list retrieve proportionally
  to the exponential of negative weighted squared
  distance. Fit nonnegative weights on coordinates
  by minimizing leave-one-request-out operation log
  loss, giving half the probability to the usual
  smoothed marginal. The marginal, representation
  and vocabulary still use all practice requests.
* Initialize every coefficient at 0.05 and use
  penalty 8 on squared departures, with a factor
  of one half. Try 40 projected Adam updates at
  0.025. Compare fitting a single common weight,
  permuting fitted weights, and independently
  shuffling teacher programs after fitting. Hold
  everything else fixed. Check gradients by
  finite differences and use direct distances
  to check batched calculations.
* Mix the retrieved distribution with the PCG
  conditional prediction before rounding, first
  at 25% and also at 50%. Compare the original
  PCG model, common and shuffled weights at
  both strengths, and shuffled teachers at 25%.
  Also estimate what happens without PCG by
  averaging retrieval with the marginal. Use
  the same stopping model for everyone. No
  stored training grade or source ID at query time.
* Predict operation log loss and rounded prices
  on independently solved practice requests from
  excluded training sources using each training
  vocabulary. Separately run the combined search
  with compiled loops on training tune at 10k
  and 175k. Freeze before regrading. Check the
  original answers and work, early stopping and
  all grades. Report solve rates, 4+, wrong,
  search work, timing and cost to learn.
* Expect the 25% mix to improve both loss and
  solves. Try live searches on excluded sources
  for a 1% reduction in loss with no more than
  0.35 points lost on average on tune, or a
  mean gain of 0.50 points with better 4+ and
  no loss at 175k. Compare to the common weight
  and shuffled weights on the qualifying metric
  for attribution. Carry a simpler successful
  control too. Require positive lower bound by
  generating program after paying practice, fit
  and deployment at covered cost before dev.
  Seed 0. No locked test. Evidence prefix
  `d28uh` under `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.
