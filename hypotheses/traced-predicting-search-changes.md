# Can an earlier search predict what another lesson will change?

## Before predicting differences between policies on the same problem

A learner could use an earlier solution to evaluate
a change in its search strategy. Replaying every
search would be expensive. [A size bound](traced-pricing-search-volume.md)
has been tried as a training objective. First
check the premise directly. Given a working answer,
can we tell **which of two other students will find
a solution sooner**? This differs from [similar
gradient updates](traced-helpful-gradients.md).
Check the actual search outcomes.

* Use the [recorded searches](traced-sampling-deep-practice.md#the-policy-improves-slightly-and-longer-solves-slip)
  of students trained with different random
  continuations. They have the same library and
  budget. For each problem, take a verified
  reference solution from the early-only student
  when possible. Otherwise take the student
  trained on all lessons if it solved. The
  random students never supply the reference.
  Verify the saved prices against each forward
  solution. No fitting to the evaluated students.
* Compare every pair on each problem. Count
  which solved when one did, and which finished
  in fewer attempts when both solved and attempts
  differed. Report these separately for the
  forward reference and for a reference ending
  in a backward join. Include the case where
  both returned the reference path. For solve
  changes distinguish a wrong submission from
  not reaching an answer. Report coverage of
  these contrasts including missing references.
  Prediction ties count as 50%. Resample
  generating programs holding all pairs together.
* Prefer lower negative log probability of the
  reference actions. Compare using actual rounded,
  clipped prices. Also use the earlier bound on
  the number of cheaper syntax trees at the
  reference path price. Include each input
  copy at price three and count all action
  arities. For a local control, compare each
  action only to those with the same argument
  types using log probabilities normalized
  within those sets. Compare with a predictor
  using only how rapidly the syntax tree count
  grows, ignoring the reference path.
* Expect the rounded price to predict at least
  70% of effort comparisons for forward
  references. Check whether it can also identify
  60% of solve changes. If effort is predictable
  but the untyped bound does not reliably reach
  80% on forward references, try estimating
  competition from the actual search chart.
  No policy at deployment has the answer. This
  is a test of signals for teaching. No tune,
  dev or locked test. Prefix `d28ja` under
  `checkpoints/learning-value-20261221/` in the
  main checkout. 2026-12-29 Pacific.

## The price and the competition predict who finishes sooner

![Predicting how different students will search](../reports/learning-value-20261221/predicting-the-faster-student.png)

**A known path can predict changes in search.**
On disagreements with a forward reference, the
[syntax tree bound](traced-pricing-search-volume.md)
picked the student that solved with 86.94%
accuracy [80.77%, 92.44%]. When both solved
with unequal attempts, it picked the cheaper
student with 82.80% accuracy [81.93%, 83.65%].
The earlier result that training on this bound
did little still stands. This result concerns
evaluating a change, for a known problem.

| Forecast with forward reference | Which solved | Lower effort | Same path | Path differs |
|---|---:|---:|---:|---:|
| Learned probabilities | 79.21% | 67.76% | 68.49% | 59.69% |
| Within argument types | 77.95% | 66.77% | 67.38% | 60.05% |
| Integer prices | 83.22% | 68.16% | 68.62% | 63.17% |
| Growth of competitors alone | 52.95% | 57.11% | 57.99% | 47.50% |
| Bound using actual prices | 86.94% | 82.80% | 84.42% | 64.98% |

* Same path requires both students to use the
  reference actions. The clipped price alone
  tied on 60.66% of effort comparisons and
  missed its 70% target. Ties get half credit.
  The bound counts competitors according to
  their arity and price, ignoring types and
  execution. Since its lower interval exceeds
  80%, skip collecting charts for now.
* A correct forward path was available on
  66.60% of solve changes and 98.12% of effort
  differences. If the other student submitted
  a wrong answer, solve prediction reached
  83.15%. If it returned nothing, 100.00%.
  Backward joins covered another 16.46% and
  1.77% respectively, with weaker predictions
  of 65.91% and 79.86%. Pair comparisons are
  dependent. Intervals resample sources with
  all their pairs.
* First reconstruction stopped on a direct
  input copy. These answers cost three in the
  grammar but return before logging a price.
  Checked their zero attempts and all other
  solution prices separately. Registration
  `e74e2337`. See `d28ja-comparisons.json`,
  `d28ja-results.json`, `launch/d28jaread.py`,
  `launch/d28jagrab.py`, `launch/d28jascore.py`,
  `d28jagrab.log` and `d28jascore.log`.
  2026-12-29 Pacific.

## Before transporting the observed effort

If a model of search is biased in the same way
for both students, the ratio may be more useful
than either absolute forecast. Multiply the
observed attempts at the reference solution by
the ratio of the two estimated search volumes.

* Same early-then-full reference policy and
  random students. Use only correct forward
  references with nonzero attempts. Estimate
  log attempts by adding the change in log
  bound to the reference log attempts. For the
  rounded path price alone keep the original
  growth rate fixed. For unrounded probabilities
  use the change in negative log probability.
  Include copying the original attempts,
  and halfway adjustment for the bound.
* On verified forward returns compare mean
  absolute log error and the fraction within
  a multiplicative factor of 1.25. Separate
  return of the same path from a different
  solution. Compare changes in effort against
  changes in the answer. In a separate test,
  predict whether a correct **forward** answer
  appears by 10k, 25k, 50k or 90k attempts.
  Here any other outcome counts as missing.
  These are prefixes, never stand-ins for a
  fresh job switching to joins earlier. Compare
  error rates and recovery on labels that
  changed. Group by source throughout.
* Expect at least 20% lower mean log error
  on identical paths and 10% lower prefix
  error against repeating the reference
  across all caps. Require both, plus better
  than using price alone on the two measures,
  before testing a more distant student.
  No training on these outcomes. Prefix
  `d28jb`, 2026-12-29 Pacific.

## Half the predicted change in log volume works better

![Estimating the attempts needed by a different student](../reports/learning-value-20261221/forecasting-search-effort.png)

**For the same solution, 55.31% less effort
error [53.40%, 57.13%].** With the square root
of the ratio of estimated search volumes,
88.43% of predictions were within a factor
of 1.25, up from 64.99% by copying the earlier
attempt count. When a different program was
found, this method increased error by 3.62%.
Those changes were rare. Among successful
forward returns, 95.00% used the same path.

| Forecast | Same path gain | Different path gain | Cutoff error | Error where label changed |
|---|---:|---:|---:|---:|
| Copy | Same | Same | 2.62% | 100.00% |
| Learned probabilities | +18.05% | −18.68% | 2.00% | 53.45% |
| Integer prices | +32.21% | −33.86% | 1.91% | 46.15% |
| Volume ratio | +37.85% | −39.47% | 1.99% | 43.88% |
| Square root | +55.31% | −3.62% | 1.65% | 55.96% |

* Gains measure the reduction in mean
  absolute log error against copying.
  The square root saved 48.34% on all
  successful forward returns. It lowered
  pooled cutoff error by 36.82% [28.39%,
  45.22%] against copying and by 0.25
  points [0.09, 0.41] against price alone.
  The full adjustment recovered more flips
  but raised too many false alarms elsewhere.
* The comparison uses correct independent
  forward references with positive attempts.
  Other students solved in forward search
  98.14% of the time here. Cutoffs test
  prefixes of the recorded forward phase
  with all other outcomes considered a miss.
  No backward rescue. This is local evidence
  from closely related policies.
* Registration `d7797e43`. See `d28jb-paths.json`,
  `d28jb-results.json`, `launch/d28jbevidence.py`,
  `launch/d28jbgrid.py` and `d28jb.log`.
  2026-12-29 Pacific.

## Before predicting the change from learning

Now change the strategy itself. Predict effort
after training from the search before training,
then reverse the roles. No new fitting or
threshold selection. Use the [matched deployments](traced-learning-shared-choices.md#recovered-functions-can-teach-a-solver-without-hints-at-deployment)
in `d28im`. They used the same forward allowance
and the same operations with fixed and
learned prices on excluded training sources.

* Keep the same reference restrictions and
  readouts. Predict in both directions.
  Compare the price of the path, the full
  ratio and its square root with repeating
  the effort. Use a fixed exponential slope
  of one half as another price control since
  the fixed solver has no probability model.
* Also try the policy with a new library.
  Reuse the original path unchanged, then
  allow calling a new function where the
  original computation matches its definition.
  Prefer the least priced representation of
  the observed tree, retaining the original
  on ties. Compare paths by expanding learned
  operations. Check the rewritten solutions
  against the old trees. The estimates cannot
  know if search will find another solution.
* Require at least 20% lower same-path error
  and 10% lower cutoff error for the square
  root compared to copying, with a gain over
  price alone, from fixed to learned prices.
  Expect compression to help with the new
  library. If transfer fails, locate the
  failure in identical computations, competing
  answers, or large changes in search volume.
  Report the fraction of problems for which
  a forecast was possible. Keep training tune,
  dev and the locked test closed. Evidence
  prefix `d28jc`. 2026-12-29 Pacific.
