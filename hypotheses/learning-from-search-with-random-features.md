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

## Random features alone do not reliably improve on counts

![Random projections in the two search procedures](../reports/learning-value-20261221/random-features-without-a-teacher.png)

**Keep counts as a control.** At 10k on stack
the fixed random map gained 1.30 points
[0.61, 2.02] over drawing a fresh map each
request, but just 0.24 [−0.35, 0.81] over
the original solver. At 100k it lost 0.24
points and raised wrong answers by 1.07
[0.56, 1.61]. In Python it gained 1.86 points
[1.17, 2.54] over equal prices and changed
solves by −0.43 [−0.98, 0.14] vs counts.

| Update | 10k | 100k | 4+ at 100k | Executions vs fixed at 100k | Python | Python 4+ |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 60.20% | 69.80% | 51.83% | 100.00% | 33.56% | 1.58% |
| Count | 60.50% | 69.26% | 51.26% | 95.59% | 35.85% | 4.32% |
| Random map | 60.45% | 69.56% | 51.22% | 102.14% | 35.43% | 4.10% |
| Direct credit | 60.37% | 70.24% | 51.83% | 99.27% | 35.23% | 3.93% |
| Redraw each time | 59.15% | 68.81% | 50.05% | 111.61% | 34.59% | 2.99% |
| Sharper | 59.31% | 67.98% | 49.30% | 109.55% | 35.20% | 4.49% |
| Softer | 60.63% | 70.21% | 52.15% | 98.03% | 35.02% | 3.43% |
| Count and mix | 60.94% | 69.88% | 51.40% | 96.71% | 35.64% | 4.73% |
| Replace prices | 57.10% | 67.43% | 50.19% | 111.21% | 35.80% | 5.01% |

* Using the table to assign credit in
  proportion to its own predictions changed
  solves by −0.68 points [−0.98, −0.37]
  against direct credit at 100k, but gained
  0.20 [0.02, 0.37] on Python. The softer
  version scored 70.04% to 70.29% across
  seeds at 100k, a pooled gain of 0.41
  [−0.07, 0.86] over fixed. The evidence
  falls short of a common rule.
* Giving the same method both local counts
  and context raised geometric mean probability
  on independent 100k choices by 41.76%.
  Its solve gain against fixed was only 0.08
  points [−0.76, 1.10]. An easier prediction
  target can hide missing skills. Try a
  [direct correction](learning-to-correct-action-memory.md)
  without projecting each request.
* Verified the fixed programs, submissions,
  grades and every price. The first check
  compared serialized lists with in-memory
  tuples. Confirmed the underlying sequences
  matched and reran after normalizing storage.
  Intervals pair streams after averaging
  projection seeds. The Python cap is 256
  applications. No charge for learning, no
  timing, tune, dev or locked test. Registration
  `6ccb32d4`, 2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/`
see `d28vs-frozen.json` and `d28vs-results.json`.
Under `launch/` see `d28vsgrid.py` and
`d28vscheck.py`.
