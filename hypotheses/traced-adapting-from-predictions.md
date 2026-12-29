# Can the learner keep updating after discarding every old question?

## Before borrowing the new requests to remember the old ones

Search supplies programs and a reason to change
the policy. Once we have absorbed their lessons,
how much has to be kept around for the **next**
update? The [constant-memory learner](traced-stream-statistics.md)
keeps a covariance and action statistics. Here keep
just the fitted policy and counts. Use its predictions
on the incoming batch to restore the influence of
earlier experience. This tests the idea behind
[Knowledge-Adaptation Priors](https://arxiv.org/abs/2106.08769)
with a changing action prior and new requests
standing in for discarded ones.

### What has to be reconstructed

An old request x has action counts y and total
mass n. The price learner predicts a distribution
p across actions. Its data gradient at weights W is
the outer product of x and np − y. The old policy
with weights U and probabilities q was fitted with
a squared weight penalty of strength λ. At an
optimum the old data gradients sum to −λU.
Subtract them from the gradient for the combined
dataset. The entire new gradient is

    new data gradient + λ(W − U) + ∑old n x (p − q)ᵀ.

The last term compares predictions, including the
different log frequency offsets in p and q. Features
must use the same coordinates. Old **labels** drop
out. If the old model stopped short of convergence,
the residual gradient remains as an error.

Approximate the sum by averaging over new action
occurrences and multiplying by the old mass. This
only requires predictions for each incoming request.
Combine them with its observed counts as soft targets,
so the number of rows per update stays the same as
learning from new work alone. It may fail when the
new inputs do not cover the old distribution.

### First compare the policies

* Use the verified submissions from the public
  100k practice in `d28aw`. Train primitive prices
  alone. No learned functions or extra examples.
  For every excluded fold, learn first from one
  of the other source folds and update on the
  remaining fold. Test both orders. Also run the
  update on only the first 10% of that incoming
  fold's sources in a fixed random order, seed 0.
  Retain all old label mass and use only the actual
  new mass. Each update is a separate experiment.
* Fix the first fit's centering and scaling. Recompute
  frequency offsets with the combined counts. Use
  regularization 16 throughout. Use the [new
  optimizer](traced-fitting-search-prices.md) to a
  per-action loss gap bound of 10⁻⁷ or better. Check
  reconstruction using all old x and masses against
  a direct combined fit, with no access to old action
  labels in the reconstruction. Also check gradients
  away from the optimum. Check all rounded price
  calculations against the ordinary policy.
* Compare the approximation on new questions against
  using just the penalty around U, just prediction
  matching with the usual penalty around zero,
  a mass-weighted average of independently trained
  weights, the first model, training only on new
  labels and the existing fixed-memory ridge learner.
  For the independence controls use each batch's own
  frequencies when fitting. Give the weight average
  the pooled frequencies. Also try fitting just the
  new labels with the pooled frequencies. Old and
  new labels are available together only for the
  reference, controls that store statistics, and
  measurement. Account for the state that survives
  between updates.
* Score on displayed questions excluded from both
  phases, without using their grades or solutions.
  Average the KL divergence from the pooled policy
  over questions and orders. Also give integer price
  disagreement. Expect matching on new inputs to
  cut divergence at least 25% relative to the best
  of the one-term and weighted-average controls for
  full updates, with fewer mismatches. Expect a
  smaller gain for small updates. Advance to solving
  for either update size with that advantage and
  improvement on most ordered splits, if exact
  reconstruction matches at least 99.99% of prices.
  Check where approximation changes the most likely
  actions even if the criterion fails. Further claims
  need timed updates, fresh search and comparison to
  full replay and fixed memory at covered cost. No
  tune, dev or locked test. Prefix `d28ay` under
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.
