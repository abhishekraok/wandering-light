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

## Reprice the computation when the language changes

![Repricing across vocabularies](../reports/learning-value-20261221/reprice-the-computation.png)

**The effect survived a large change of strategy.**
From fixed to learned prices on the same operations,
transporting effort by the square root of the volume
ratio reduced mean absolute log error on identical
trees by 69.83% [68.66%, 71.02%]. Budget prediction
errors fell from 9.58% to 3.29%, a 65.72% reduction
[58.10%, 72.86%]. Using only path prices at the old
growth rate gave 11.76% error. Using a fixed slope
of one half gave 9.80%.

| Strategy change | Reference coverage | Effort gain, same tree | Gain, all successful trees | Cutoff error, copy | Forecast |
|---|---:|---:|---:|---:|---:|
| Learn prices | 62.64% | +69.83% | +66.56% | 9.58% | 3.29% |
| Restore fixed prices | 69.90% | +69.83% | +68.41% | 17.46% | 6.38% |
| Learn prices and functions | 62.64% | +40.32% | +36.08% | 10.13% | 7.58% |
| Also re-encode the path | 62.64% | +70.36% | +65.71% | 10.13% | 4.22% |
| Add functions to a learner | 69.90% | −53.66% | −57.70% | 5.07% | 7.72% |
| Also re-encode the path | 69.90% | +61.39% | +48.79% | 5.07% | 3.82% |
| Remove functions and restore fixed prices | 71.12% | +70.42% | +61.61% | 19.18% | 9.30% |

* Best used for rough budgets. On the shift
  from fixed to learned prices just 18.79% of
  same-tree predictions were within a factor
  of 1.25. Copying gave 3.24%. All estimates
  depend on having a correct prior answer.
  They say little about which unsolved
  problems a different strategy will unlock.
* With a new vocabulary, minimize the cost
  of the same computation using the new
  calls. This changed 28.85% of reference
  paths from fixed prices and 30.03% from
  learned prices. First check stopped because
  the tree builder orders children of declared
  commutative operations. Compared expanded
  trees using that convention. Every cheaper
  rewrite also passed replay on all shown
  and withheld inputs. No filtering of the
  forecasts by replay.
* Registration `f3df57a1`. See `d28jc-paths.json`,
  `d28jc-results.json`, `d28jc-replay.json`,
  `launch/d28jcdata.py`, `launch/d28jcgrid.py`,
  `launch/d28jcreplay.py`, `d28jcgrid.log`
  and `d28jcreplay.log`. 2026-12-29 Pacific.

## Before making effort forecasts reusable

* Implement the untyped volume calculation
  for positive integer costs of nullary,
  unary and binary operations. Keep the stack
  adapter separate from that calculation.
  Test the bound against small explicit tree
  counts. Test changes of price, input
  multiplicity and tied arguments in a
  learned function. Reproduce the forecasts
  for fixed to learned prices and for adding
  functions to the fitted policy.
* An earlier solution, action tables for both
  policies and the input arities are given.
  Measure making the predictions, including
  re-encoding each original tree. Time the
  ordinary solver on exactly the same requests
  with those same prepared target prices. Keep
  input encoding in the ordinary search path.
  Include no external grading in either timing.
  Check the actual search decisions and attempts
  against the deployment records. Use fresh
  processes with a warmed engine, alternating
  order and the same CPU affinity. Report
  the median on CPU and elapsed.
* Expect at least 80% lower evaluation time
  without any library changes, 50% with new
  functions, and agreement to numerical
  precision. This measures a tool for estimating
  search effort during learning. It cannot find
  a solution. No new grades, tune, dev or
  locked test. Prefix `d28jd`. 2026-12-29 Pacific.

## Forecasting costs less than 7% of rerunning search

![Cost of forecasting](../reports/learning-value-20261221/forecast-cost.png)

**A quick way to evaluate a proposed change on
known solutions.** The [public function](../experiments/traced_fragments/volume.py)
reproduced both sets of forecasts above to within
10⁻⁹ in log attempts. See the [worked example](../docs/GUIDE.md#estimate-a-change-in-search-effort)
and [tests](../tests/test_traced_volume.py).

| Strategy change | Search CPU / elapsed, s | Forecast CPU / elapsed, s | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|
| Learn prices | 2.808 / 2.945 | 0.189 / 0.198 | 93.27% | 93.26% |
| Add functions | 4.729 / 4.969 | 0.291 / 0.306 | 93.84% | 93.84% |

* Medians over alternating orders on the same CPU
  set with single-threaded BLAS. All rewrites and
  both volume computations charged. Prepared prices
  and requests, warm engine, solver input encoding
  charged to search, grading outside both. These
  comparisons cover 62.64% and 69.90% of training
  exclusions respectively. With an earlier solution
  and recorded effort, they predict whether the new
  **forward** search can meet a budget. A forecast
  cannot supply a solution or assess entirely new
  discoveries.
* Fresh solver programs, actions, terminations,
  joins, attempts and executions matched the archives
  throughout. The first check stopped at a tuple
  saved as a JSON list. Normalized containers in
  the check after timing and repeated the interrupted
  cell. Retained the completed forecast.
* Registration `4181f444`, implementation `790a30d1`.
  See `d28jd-results.json`, `d28jd-prepared.json`,
  `launch/d28jdcell.py`, `launch/d28jdgrid.py`,
  `launch/d28jdreplay.py`, `launch/d28jdrepeat.py`,
  `d28jd.log` and `d28jdrepeat.log`. 2026-12-29 Pacific.

## Before using a rejected solution without a correction

**Can the forecast help on an actual failure?**
To use the earlier result a learner has to know
a verified path. Many searches return a program
that fits the examples and fails the check. Such
a mistake can be known even when there is no
[preferred alternative](traced-relative-feedback.md).
Making the mistake more expensive might keep
another student from repeating it, or just make
room for a different failure.

* Use the same independently graded students
  trained with random continuations. First take
  a wrong forward program from the early-only
  policy. Then take a wrong forward program
  from the fixed policy of the vocabulary study.
  Include only positive-attempt returns. Never
  consult a reference success. The first case
  has matching vocabularies. In the second,
  price the cheapest encoding of the old tree
  with each new vocabulary.
* On pairs of students where exactly one
  repeats the expanded mistake, predict that
  it has the lower log volume bound for that
  path. The primary question is whether the
  higher bound predicts the correct student
  when exactly one solves. Include new wrong
  answers and blanks and separate cases where
  the loser repeated the mistake. Compare
  raw action surprise, rounded cost and the
  growth rate alone. Give ties 50%. Measure
  coverage of all solve disagreements and
  also the expected effect of choosing the
  highest bound across students per request,
  breaking ties uniformly. Use a uniform
  choice if ineligible. Report conditional
  and overall gains over uniform, and the
  gain possible with perfect selection on
  eligible problems. No selection costs or
  benefit on unseen questions assumed.
* Expect at least 70% pairwise on repetition.
  Require 60% on solve changes with a positive
  gain over chance at 95% by generating
  program and a 0.25 point overall gain from
  choosing, using the fixed reference, before
  trying to learn from delaying mistakes.
  No fitting, tune, dev or locked test.
  Prefix `d28je`. 2026-12-29 Pacific.

## Delaying a known mistake helps when it would recur

![Forecasts from a rejected answer](../reports/learning-value-20261221/forecasting-repeated-mistakes.png)

**The old mistake matters.** With an incorrect
answer from fixed search, the log volume bound
picked the successful student on 71.69% [57.99%,
85.71%] of eligible solve differences. This rose
to 93.52% if the loser repeated the mistake
and fell to 50.45% if it made a different one.
Choosing across students raised overall solve
from 75.08% to 75.22%, a gain of 0.14 points
[−0.01, +0.30]. Below the 0.25 point target
even before paying for selection.

| Source of rejection | Solve changes covered | Repetition prediction | Solve prediction | Action surprise | Rounded cost | Growth alone |
|---|---:|---:|---:|---:|---:|---:|
| Early practice | 24.98% | 79.43% | 79.03% | 72.66% | 73.97% | 48.69% |
| Fixed prices | 20.49% | 88.92% | 71.69% | 69.41% | 68.72% | 46.12% |

* The last three columns predict which student
  solved. Early failures covered 12.62% of all
  requests. On them, selection raised solve
  from 3.91% to 6.18%, against 8.11% available
  with perfect selection. This gives +0.29
  points [0.08, 0.51] overall. Fixed failures
  covered 12.52%. On these, solve rose from
  19.50% to 20.62%, against 22.57% available.
* With early practice, 89.51% of covered
  solve disagreements involved the old mistake.
  With fixed prices only 49.32% did. No eligible
  disagreement involved a blank. Repetition
  means matching the expanded expression up
  to commutative ordering. No repetition
  passed grading. These are changes on the
  same problems with earlier feedback. No
  inference on new requests.
* Registration `30bd1b92`. See `d28je-data.json`,
  `d28je-results.json`, `launch/d28jedata.py`,
  `launch/d28jegrid.py` and `d28je.log`.
  2026-12-29 Pacific.

## Before selecting a single policy revision

Per-problem effects can cancel across problems.
A cheap estimate could help a learner decide
which revision to deploy from its old search
log, even before running the revisions on fresh
problems. Test **transfer of the ordering**.

* Compare the existing training exclusions from
  [identifying functions](traced-learning-shared-choices.md#recovered-functions-can-teach-a-solver-without-hints-at-deployment)
  and [deeper practice](traced-sampling-deep-practice.md#the-policy-improves-slightly-and-longer-solves-slip).
  Keep independent matching, shared, names,
  the recovered library, the original full
  library, early practice, both planned
  continuations and full practice with the
  early library. Omit the known duplicate
  without revisits. Also compare within
  the closely related random continuations.
  Outcomes on these policies are known.
  This is a retrospective diagnostic.
* Use only the fixed policy as an earlier
  log. For each positive-attempt forward
  program, forecast log effort under each
  learner after recoding it. Score by the
  average decrease in predicted log effort,
  reversing sign for known wrong submissions.
  Compare positive paths alone, negative
  alone, action surprise on verified paths,
  total rounded price, and predicted retention
  at the forward limit. For retention use a
  logistic function of log budget minus
  predicted log effort, only on positives.
  As a costly control use the actual solve
  rate obtained from running the candidate
  policies on the selection set.
* Split generating sources evenly at random,
  keeping each fit paired with its own
  exclusions. Pool across folds. For each
  split, select by scores on one side and
  compare solve on the other, then reverse.
  This holds out selection requests from
  assessment. Folds can share training
  sources. Report mean pairwise accuracy
  over unequal solves, ties at 50%, expected
  solve gain over uniform choice and gap to
  perfect selection, for full 100k search.
  Inspect 10k and 90k forward outcomes as
  well. Include the same-set ordering to
  locate any generalization gap.
* Expect at least 75% ordering accuracy for
  unlike policies. To try optimizing with
  the signed statistic require at least 60%
  on close policies, a positive gain on
  both panels and an advantage over the
  positive-only statistic on close policies.
  No inference cost or solve claims, new
  searches, tune, dev or test. Seed 894202.
  Prefix `d28jf`. 2026-12-29 Pacific.

## Large revisions transfer and small ones are hard to rank

![Choosing a revision](../reports/learning-value-20261221/choosing-between-revisions.png)

**Use the verified solutions alone for a rough
comparison.** Among different training methods,
estimated effort on them gave 92.93% agreement
on the ordering of solve rates across halves.
Simply using total path price reached 92.96%.
On closely related policies they fell to 44.37%
and 43.69%. Even running the candidates on the
selection set gave 45.27%. Avoid choosing among
similar fits on the basis of this evidence.

| Rule at 100k | Different methods | Gain | Random lessons | Gain |
|---|---:|---:|---:|---:|
| Signed effort | 92.16% | +1.34 pp | 41.65% | −0.06 pp |
| Verified only | 92.93% | +1.37 pp | 44.37% | −0.02 pp |
| Rejected only | 23.12% | −3.77 pp | 44.04% | −0.01 pp |
| Action surprise | 92.25% | +1.43 pp | 44.32% | −0.06 pp |
| Rounded price | 92.96% | +1.38 pp | 43.69% | −0.06 pp |
| Soft retention | 79.28% | +0.56 pp | 51.10% | +0.04 pp |
| Actually run | 89.19% | +1.32 pp | 45.27% | −0.02 pp |

* Gain in percentage points over uniform choice,
  74.18% and 75.08% respectively. Perfect choice
  on each assessment set would reach 75.79% and
  75.49%. Same-set agreement for signed effort
  was 97.22% and 38.46%. Focusing on the 10k
  forward cutoff gave 85.01% and 63.18% across
  halves. At 90k forward these were 92.47%
  and 45.90%. The signed statistic missed
  the criterion.
* Making familiar mistakes harder to reach
  alone picked weak policies. Good learners
  can make both correct and incorrect answers
  easier to find. This differs from the
  [case of a particular mistake](#delaying-a-known-mistake-helps-when-it-would-recur)
  on a particular request.
* Retrospective, repeated random halves of
  generating sources within each fold. The
  actual-run control selects on the specified
  endpoint. Other rules only see the old
  log and candidate prices. Retention uses
  the 90k forward limit throughout. Reused
  folds and candidates. No independent
  confidence claim or cost comparison.
  Checked archived audits, library order and
  prices. Used the recorded forward attempts.
  Public log forecasts agree within 10⁻⁹.
* Registration `c60a9ff2`. See `d28jf-data.json`,
  `d28jf-results.json`, `launch/d28jfdata.py`,
  `launch/d28jfgrid.py` and `d28jf.log`.
  2026-12-29 Pacific.
