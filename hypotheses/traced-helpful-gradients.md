# Which solutions teach a lesson that other problems share?

## Before weighting lessons by agreement between updates

A solution can be hard to find and still teach very
little. It can also be easy to find and illustrate a
common step on hard problems. Look for a direct measure
of what a small update on one solution would do to
**other solutions**. This uses the gradient inner
product behind [TracIn](https://arxiv.org/abs/2002.08484)
at initialization only. No validation answers or
additional search.

[Learning progress](traced-learning-progress.md) measured
how the effort to find a solution changed across searches.
[Choosing requests](traced-choosing-questions.md) considered
how much the inputs might tell us in advance. Here keep
the practice and inventions fixed. Change only how the
observations contribute to the first conditional fit.

* Use the [100k verified one-pass practice and PCG
  fit](traced-fitting-search-prices.md). Restore the
  compressed solutions and original classifier for
  each training complement and full practice. Require
  original prediction parity before interpreting the
  comparison. Keep scaling, regularization, prior,
  action vocabulary, library and optimizer fixed.
* For each program take its standardized task features
  x and its vector of action counts y, excluding input
  reads. Let p be the unconditioned action probabilities
  of the fit, m the sum of y, and r = y − m p.
  The first weight update is proportional to
  x rᵀ. Score a solution by the sum over solutions
  from **other generating sources in the training
  complement** of the cosine of their two updates.
  Calculate each cosine as the product of the cosines
  of x and of r. Assign zero to undefined cosines.
  This is a local prediction of transfer, not an
  estimate of final search improvement.
* Give each active solution weight 0.5 to 1.5 by
  fractional rank of its agreement, averaging ties.
  Preserve total action weight by one common scaling.
  Primary gives more weight to agreement. Compare
  reversal to favor idiosyncratic solutions, a shuffle
  within action count bands (one, two, three, four
  or more, seed zero), and agreement of features
  alone or residuals alone. Also check unnormalized
  gradient products with the same rank rule.
* First measure prediction of the excluded sources'
  verified untrained search actions rewritten in the
  training vocabulary. Report paired 95% intervals
  by generating program for action log loss and
  separately for 4+. As a harder check compare the
  log odds of verified paths with paths that failed
  on other examples in the training archive, where
  both fit the same displayed question. Never supply
  an excluded answer to training. Match the comparison
  to the current vocabulary or skip it explicitly.
* Try live search on training tune if agreement or
  reversal improves overall action loss by at least
  0.5%, also improves at 4+ and beats shuffling, or
  yields at least a point of gain on paired program
  preferences with no more than 0.5% extra action
  loss. Prefer the primary rule. No selection by
  dev or locked test. A successful screen would
  still need a measured cost comparison including
  learning and the ordinary search it could buy.
  Evidence in `checkpoints/learning-value-20261221/`,
  prefix `d28du`. 2026-12-29 Pacific.
