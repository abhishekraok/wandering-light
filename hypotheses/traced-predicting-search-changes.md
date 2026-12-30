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
