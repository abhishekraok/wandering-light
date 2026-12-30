# Which parts of a request describe every example?

## Before adapting the summary to each request

Suppose almost every displayed answer shares an
obvious property with the input. An exception
might make it clear that the apparent rule is
accidental. The usual policy stores the mean and
spread of each property. It cannot tell which
properties change **together**. Can we use those
changes to emphasize what the examples have in
common, at the same feature width?

[Murray and Perronnin](https://arxiv.org/abs/1406.0312)
pool local descriptors so they have similar dot
products with the result. Apply this idea to
examples of a requested computation. Unlike the
[earlier stability penalty](traced-consistent-views.md),
adapt the summary separately on each request,
including those the solver cannot yet answer.

* Start from the [ordinary price features](../experiments/traced_fragments/policy.py).
  For each shown pair use the description of the
  result and the relations to each argument
  averaged and maximized over arguments. Standardize
  by the center and scale of the request means
  on verified practice only. Let m be the mean of
  these vectors in a request, V the matrix of
  deviations from m divided by the square root of
  the number of examples, C = Vᵀ V. Replace m by

      u = (I + C / (a trace(C)))⁻¹ m.

  This minimizes the squared change to m plus
  the variance of the per-example dot products
  divided by a trace(C). Leave m alone for zero
  variation. Solve in example space. Keep all
  original spread and distinctness features. Use
  a = 0.1, then 1 and 0.01 to check dependence on
  regularization. Refit exactly the original
  architecture with that representation and the
  same original normalization.
* Compare shrinking only the norm to that of u,
  changing only direction, dropping off-diagonal
  entries of C, and changing the signs of its
  axes before estimating u. The sign control
  multiplies columns of V by fixed random signs,
  keeping m, individual variances and eigenvalues
  unchanged. Use seed 0. Also apply the full
  transform only when predicting, leaving the
  fit unchanged. Check the linear system, invariance
  to example order and duplication of the pairs,
  direction change and stability of dot products.
* Use the [same action predictions](traced-learning-a-basis.md#first-question-how-well-does-it-predict-actions)
  on plain 100k verified paths from excluded
  training sources. Keep PCG, penalty 16 and
  each training complement's compressed language
  fixed. Confirm the baseline. Score relative
  reduction of action log loss on all answers and
  4+, including a separate check on learned calls.
  Pair by generating program. This is a diagnostic
  conditional on a successful search.
* Expect that equalizing dot products helps on
  long programs. Advance to search for at least
  0.50% less loss overall with positive paired
  95% lower bound and improvement on 4+. Carry
  the relevant norm and sign controls. To credit
  covariance require beating both controls.
  Prefer full, direction alone, diagonal, norm
  alone then changing predictions only in the
  order of strengths above. Require a paid
  comparison before recommending any change.
  No tune, dev or locked test. Prefix `d28rj`
  under `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.
