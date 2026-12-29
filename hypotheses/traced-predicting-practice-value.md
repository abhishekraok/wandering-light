# Can the solver learn where deeper practice pays?

## Before predicting returns from the first part of practice

Practising at 25k [did not teach as much as 100k](traced-when-to-stop-practice.md#more-search-did-not-restore-the-value-of-longer-practice).
The expensive cases include both real discoveries and
fruitless searches. Can the learner predict the difference?
The objective is an improved solver on future requests
after charging the cost of learning. The first test asks
whether the learner can even predict where extra computation
will yield more verified lessons.

[Selecting computations](https://proceedings.mlr.press/r10/hay12a.html)
motivates valuing an extra computation by the improvement
it can deliver. [Predicting runtimes](https://proceedings.mlr.press/v129/tornede20a.html)
also motivates conditioning on searches that have not
finished yet. Earlier work here picked a [subset to practise](traced-choosing-questions.md),
[allocated retries](traced-choosing-what-to-practise.md)
or [changed the depth of a whole batch](traced-practice-horizon.md).
Here choose a depth for each request before executing it.
Never run a second search on the same practice problem.

* Replay on mining requests with audited 25k, 50k and
  100k practice, the same initial solver, joins, lift
  and selective verification. Use real shorter searches.
  Rotate which source fold supplies the initial long
  practice. On the rest only use visible features before
  the decision. Bill 100k for the pilot, using actual work
  for early exits. No information from shorter runs in
  fitting or deciding. This is a screen for whether to
  train new solvers, with no wall time claim.
* The short solver can search forward up to 22.5k before
  switching to a different strategy. Restrict pilot
  regression to requests that used more than that much
  work. Predict a **later verified forward answer** with a
  linear ridge model on the ordinary price features. A
  backward answer may already be available cheaply.
  Compare a model predicting any later success, one
  predicting full-search success without conditioning,
  and the expected performance of a uniform random
  allocation at matched attempt cost. Include a fixed
  50k and a perfect-information allocation for context.
* On the rest, give the top half 100k and the others 25k.
  Report the same choice at a quarter and three quarters.
  Measure actual attempts, solves in practice, and what
  share of the additional verified examples found only
  with deeper search is retained. Also report losses
  where the shorter method was right. Compare the same
  requests with all 25k or all 100k after a common pilot.
  Bootstrap original source groups across rotations.
  The random comparison mixes short and long histories
  at a single probability matching mean attempts in the
  remainder. It is a diagnostic benchmark.
* Predict positive returns over random for the conditional
  forward predictor. Require the primary half allocation to
  recover at least 70% of the additional answers in the
  remainder with no more than 80% of the full attempts
  including the pilot, at least +0.40 points over matched
  random on all practice requests with positive paired
  lower 95% bound, and no loss against predicting success
  on all requests. Before a live run require evidence that
  the extra examples help transfer, using [the crossed
  fits](traced-when-to-stop-practice.md#before-separating-missing-skills-from-missing-supervision).
  Preserve full source separation when rebuilding the
  pilot for transfer. No tune, dev or test. Evidence
  in `checkpoints/learning-value-20261221/`, prefix
  `d28x`. 2026-12-28 Pacific.

## Predicting returns from the request missed the target

![Attempt-matched return from deeper practice](../reports/learning-value-20261221/practice-value.png)

**Do not promote this policy.** After the pilot, assigning
100k to the top half by predicted late forward success
recovered 49.46% of the new successes available at 100k.
The goal was 70%. It retained 33.33% of the rare answers
unique to 25k. Work including the pilot was 75.41% of full
practice. Practice solves were 68.14% versus 67.98% for
the uniform lottery at matched expected work, a gain of
+0.16 points [−0.09, 0.42]. All scores here are training
coverage. No new deployment was run.

| Extra work assigned to | Attempts | Retained new successes | Practice solves | Random at matched work |
|---|---:|---:|---:|---:|
| Top 25% for forward success | 65.26% | 29.61% | 67.53% | 67.23% |
| Top 50% for forward success | 75.41% | 49.46% | 68.14% | 67.98% |
| Top 75% for forward success | 87.44% | 72.54% | 68.91% | 68.87% |
| Top 50% for any late success | 78.77% | 45.41% | 68.05% | 68.23% |
| Top 50% for any success | 75.51% | 37.60% | 67.75% | 67.99% |

The top quarter gave +0.30 [0.09, 0.52] against random.
The primary half beat ranking by overall success by +0.39
[0.05, 0.75] at nearly the same cost. It gained +0.10
[−0.19, 0.39] over predicting any late success. These
are 95% intervals across source groups holding the fitted
choices fixed. The comparisons reuse the same histories.

With the pilot charged, using the short search on all
remaining tasks gave 66.59% on 56.53% of the attempts.
Choosing correctly with advance knowledge could give
69.96% on 61.01%, by preferring success and breaking
ties on work. Unconditional 50k gave 67.17% on 59.12%.
The gap justifies looking for evidence **inside** a search
before deciding how much farther to take it.

The pilot fit used centered ridge regression with penalty
16 and the standard scale floor. Shorter searches were
used for scoring only. Across overlapping practice sets
the original outcomes, work and joins agreed. See
`d28x-results.json`, `d28x.log` and `launch/d28xgrid.py`.
2026-12-28 Pacific.

## Before using a budget rule to acquire experience

**Can the learner afford to practise longer on
inexpensive searches and still learn the right
things?** [Late discoveries](traced-when-to-stop-practice.md#deeper-practice-also-teaches-when-to-use-a-function)
taught the solver when to use new functions.
[Execution counts](traced-compute-allocation.md#the-live-scheduler-fits-the-150k-budget-by-a-narrow-margin)
helped allocate deployment work. Transfer the
same simple fixed rule back to the learner.
The solver has no learned functions or prices
yet. It has no history to calibrate against.

* Use the [public extension](../docs/GUIDE.md#give-inexpensive-searches-more-attempts)
  at 25k practice with an upper limit of 100k.
  If actual executions are at most half of
  forward attempts when the 90% forward allowance
  is spent, continue to the higher limit and
  adjust the backward allowance too. Secondary
  test with a 50k start. Run the 25k, 50k
  and 100k fixed controls in the same experiment.
  Check every choice against the corresponding
  search and independently regrade. Verify
  control parity with earlier practice.
* Rotate across the same source complements.
  Each method pays for one live practice search
  per training request, selective verification,
  new definitions and a PCG fit. Check practice
  coverage, recovery of verified solutions unique
  to deeper practice and loss of shorter successes.
  Compare with uniform practice and with the
  expected return of randomly mixing the two
  depths to match solver CPU. No pilot. No extra
  observations. The primary test is **what the
  resulting solver does on other requests**.
* At 150k deployment per request, compare the
  fresh learners, keeping ordinary grading. Pair
  by generating program. Report whole-job CPU
  and elapsed with warm builds and one rotation
  per complement as a screen. Expect cheaper
  practice to free at least 10% of the full job.
  For either strategy within 0.50 points of
  100k practice overall and 1.00 at 4+ with
  at least 5% saved on both clocks, promote the
  cheaper survivor to a repeated comparison.
  Check uniform shorter practice by the same
  rule. Reinvest savings, include the best
  fixed alternative at covered cost and require
  independent evidence of transfer before any
  dev. No tune, dev or locked test here.
  Prefix `d28cb`. 2026-12-29 Pacific.
