# Can a search learn which parts of a request to remember?

## Before extracting directions that matter on different sources

A large set of request features can be useful for
discovering how to predict actions. Once those
relations are known, could later learners use a
much smaller set? A change of basis would shrink
the weights, stored examples and the cost of
learning a **new** action from a stream. It could
also forget distinctions the first actions never
needed. Test this on old and newly introduced
operations. See [linear representation learning
across tasks](https://proceedings.mlr.press/v139/tripuraneni21a.html)
for the broader question. The statistic below is
a proposal for these search logs.

### Separate a shared direction from a single source's vote

Let x be the standardized features of a request,
y the action counts in a verified solution and p
their smoothed marginal distribution over practice.
Write n for the length in priced actions. For each
source g, sum the outer products

    G_g = ∑ x ((y − n p) / √p)ᵀ.

This measures how the action mix changes with
the request. A direction supported by one source
only can have a large squared norm. Score it by
agreement **across** sources instead. In particular,
take the leading eigenvectors of

    M = G Gᵀ − ∑ G_g G_gᵀ       where G = ∑ G_g.

This compares predictions for the same action in
different source groups. M can have negative
eigenvalues. The shared centering and marginal p
still depend on all training sources. Do not
interpret it as an unbiased population estimate.

### First question, how well does it predict actions?

* Use the [same fixed folds and program
  encodings](traced-pairing-evidence.md#before-comparing-real-and-broken-pairs)
  as the pairing study. Verified plain 100k
  practice only. Reuse the original dictionary
  of 96 learned functions within each training
  complement. Measure predictions on compressed
  solutions from **excluded** sources. No fit
  sees these identifiers or decisions. Make the
  same source contribute to just one group even
  when its input values change.
* Learn the basis from frequencies of **primitive**
  steps in the original programs. Use that fixed
  basis to price the compressed solutions,
  including the learned functions. Also check a
  basis learned directly from the compressed
  actions. Compare retaining the self terms
  (ordinary squared gradients), input principal
  components, random orthonormal directions
  with seed 0 and the full feature set. Use 32
  directions first. Inspect 16 and 64 as scale
  controls. Keep the first r directions even if
  the last ones have nonpositive scores. Check
  against explicit sums and orthogonal projections.
  The [standard fit](traced-fitting-search-prices.md)
  uses PCG for 40 steps with penalty 16. Do not
  renormalize the projected features. Validate
  logits and prices with the ordinary solver.
* Report the percentage change in action log loss
  against the full model, paired by source.
  Separate longer problems and the new actions.
  Also report top action coverage and numerical
  memory including the projection. Count the
  cost of finding the basis separately in any
  timed comparison.
* Expect the primitive basis at rank 32 to reduce
  loss by at least 1% against input PCA and the
  random control, and preserve full log loss
  within 1% overall and 2% at 4+. Expect dropping
  self terms to improve over keeping them. Credit
  this only with a positive paired lower bound.
  If the transfer fails but the new basis qualifies,
  try learning the basis after discovery. For a
  simpler control within the same full-model
  limits, keep it in the solve comparison even
  when the supervised methods miss. To qualify
  for that comparison also require at least 50%
  less weight storage after charging the basis.
  Action prediction is a screen. Any recommendation
  needs solves, full costs and a check of what is
  retained across a change in tasks.
* No tune, dev or locked test. Prefix `d28bf` in
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.
