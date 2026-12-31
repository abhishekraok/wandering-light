# Can a small random feature map teach a solver as it works?

## Before removing the donor entirely

[Matching the sharpness of advice](learning-to-use-a-foreign-policy.md#before-matching-the-concentration-of-the-advice)
made random projections competitive. But
even that control used the source policy's
input scaling and sorted probabilities. Try
discarding the source, its training data,
and every vocabulary correspondence. Learn
a conditional distribution from scratch
as each request arrives. Retain only moments
and a small table of counts.

* Keep the earlier shuffled blocks for stack
  and the [same streams for Python](learning-to-use-a-foreign-policy.md#before-asking-a-stack-policy-to-guide-python).
  Use the shared anonymous relation features
  without type indicators. Center and scale
  by preceding requests in this block with
  standard deviation floored at 0.25. Include
  every request in the moments. Normalize to
  unit Euclidean length, using zero when
  there is no history or no residual.
* Draw a fixed matrix of independent standard
  Gaussian entries with 64 columns. Softmax
  twice the projection of the unit vector.
  Use the resulting distribution p to mix
  rows of a table A. Each row holds a
  normalized distribution over local actions,
  starting with one unit of evidence spread
  uniformly. Each action in a prior answer
  gives one vote to divide among rows. Primary
  update splits it in proportion to p times
  the corresponding column of A. Compare
  to splitting by p alone. Update once per
  submission and omit reads. Learn from
  the solver's own paths without grading.
* Multiply native probabilities by the
  ratio of pA to the average row of A,
  normalize and apply the log change to
  starting prices. Include redrawing the
  projection on every request, sharpened
  logits with factor four, and using unit
  logits. Average projection seeds 0, 1, 2.
  Compare to native prices alone and adding
  local counts to one vocabulary of evidence
  distributed by native probability. Also
  try starting the main rule at those count
  probabilities. Include an absolute forecast
  pA priced directly in place of the native
  distribution. All methods keep the same
  unrounded base offset and rounding. Spell
  out the effect of each control on a common
  path from the fixed solver.
* Use stack limits 10k and 100k, Python
  allowance 256 applications. Reconstruct
  the entire update, check reference answers
  and grade after freezing. Pair by block
  after averaging seeds. Report solve rates,
  longer problems, work and geometric mean
  probability lift on independent decisions.
* Expect at least one point over native
  prices at 10k and on Python, positive
  95% lower bounds over native, redrawn
  projections and counts, no loss on longer
  programs or at 100k, at most 0.5 more
  points wrong on stack, and no growth
  in executions. Require the same against
  direct credit to prefer the more complex
  update. Only consider a timed comparison
  for a method that also passes the simpler
  controls. No donor or tuning set. No dev
  or locked test. Prefix `d28vs`,
  2026-12-30 Pacific.
