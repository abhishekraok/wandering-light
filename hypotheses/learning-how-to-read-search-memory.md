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

## Better predictions fail to identify the best search

![Forecasting excluded practice and solving on training tune](../reports/learning-value-20261221/learning-a-search-distance.png)

**Keep the conditional solver for now.**
Retrieving 25% of the probability mass using
a learned distance reduced operation loss by
0.60% [0.16%, 1.06%] on excluded training
sources, below the 1% target. On training
tune it gained 0.34 points at 10k but lost
0.34 at 175k. The surprise is that the learner
using the marginal instead of the conditional
model passed the solve screen.

| Prediction | Loss change | 10k solve | 10k 4+ | 175k solve | 175k 4+ | 175k wrong |
|---|---:|---:|---:|---:|---:|---:|
| Conditional | — | 73.20% | 61.06% | 77.32% | 69.03% | 17.87% |
| 25% retrieval | −0.60% | 73.54% | 64.60% | 76.98% | 68.14% | 18.90% |
| Common weight | +0.20% | 72.51% | 61.95% | 76.98% | 68.14% | 18.21% |
| Shuffled weights | +0.83% | 72.16% | 61.95% | 77.32% | 69.03% | 17.87% |
| Shuffled teachers | +4.22% | 71.13% | 54.87% | 77.32% | 69.03% | 17.87% |
| 50% retrieval | +1.32% | 73.54% | 62.83% | 77.32% | 69.03% | 18.90% |
| Common weight | +2.28% | 71.82% | 59.29% | 76.29% | 67.26% | 19.24% |
| Shuffled weights | +3.93% | 71.82% | 60.18% | 76.98% | 68.14% | 18.56% |
| 50% with marginal | +9.69% | 73.88% | 61.06% | 78.35% | 69.91% | 17.18% |

* The last row gained 1.03 points at 175k
  [−1.35, +3.50] while paying 4.40% more
  attempts and 7.80% more deployment CPU.
  Its corresponding controls without the
  conditional model still need testing. Fitting
  both distance models, including derivative
  checks, cost another 2.58 CPU seconds.
  Timing uses a single order and the models
  include unused controls. The 25% conditional
  mix changed 54.29% of prices, 7.90% of
  submitted answers and used 7.19% more CPU
  at 175k.
* Recovered original prices and training
  paths, checked batched vs individual prices,
  early decisions, work for the unchanged
  solver and independent regrading. The
  teacher shuffle used seed 1 separately from
  weight permutation with seed 0. Registration
  `7dc3f9b5`, 2026-12-30 Pacific.

See `d28uh-learn.json`, `d28uh-frozen.json`,
`d28uh-results.json`, `launch/d28uhlayer.py`,
`launch/d28uhentry.py`, `launch/d28uhcell.sh`,
`launch/d28uhgrid.py` and `launch/d28uhscore.py`
in `checkpoints/learning-value-20261221/`.

## Before replacing the conditional model on excluded sources

* Use the same training folds and saved memories
  with the practice source of every scored
  request excluded. Repeat the mixture of equal
  parts learned retrieval and marginal. Compare
  to conditional alone, marginal alone, and
  replacing the learned weights with their
  permutation or a common fitted weight in
  the same mixture. Include the original
  25% conditional mix as a diagnostic.
* Keep 10k and 175k, the same practice,
  vocabulary, stopping model, compiler, joins,
  and additional search methods. Verify prices,
  unchanged decisions and grade every submission
  independently after freezing. Pair by source.
  Include solve, 4+, wrong, and work. Inspect
  executed calls on successes shared with
  the conditional policy.
* Predict the marginal mix at 175k gains
  0.50 points and solves more at 4+. Require
  a positive lower bound and at most 0.25
  points lost at 10k. Also check the same
  rule exchanging limits. Compare to all
  simpler controls before giving credit to
  selection of the metric. Charge practice,
  fitting and deployment against longer
  conditional search on either success.
  Preliminary timings here include unused
  parameters. No dev or locked test. Prefix
  `d28ui`, 2026-12-30 Pacific.
