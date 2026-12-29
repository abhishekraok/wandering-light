# Can search learn when more computation is worth paying for?

## Before measuring, 2026-12-21 Pacific

**Prediction.** A problem that rarely yields a new answer
after the first short search should often stop there. This is
a different target from judging the difficulty of the whole
problem. Easy problems often finish by themselves, so successful
early searches can be uninformative about a decision to continue.
Compare a predicted *return on further search* to a simple
limit and to predicting only cost or success.

[Per-instance solver selection](https://arxiv.org/abs/1111.2249)
predicts performance on a new problem. [Adaptive allocation of
test-time compute](https://arxiv.org/abs/2506.12721) exploits
differences in problem difficulty. Here there is one search
engine and one frozen [counterexample student](traced-counterexample-teacher.md).
The additional decision is when to stop. It uses information
already available to the price predictor. There is no access
to hidden inputs or answers during inference and no updates
between evaluation tasks.

1. Start from the first submissions in the existing 50k
   fixed-price pass, then the price-only [stream](traced-stream-learning.md).
   Compare with logs from the same kind of learned policy if
   needed. Learn a small regularized linear predictor from
   training problems that still consume work near a short
   cap. Predict whether the rest of the search produces a
   submission, or a verified answer if allowed to see training
   grades. Also predict remaining CPU cost. Use the same
   normalized features of the shown examples, ridge or logistic
   regression with regularization 16. Screen prediction of
   late answers per unit cost, answers alone, cost alone,
   all-task success and a random ordering. A simple baseline
   uses only the size of the problem. Fit and calibrate on
   the mining groups. The cases used to fit these models must
   be disjoint from those they evaluate, including all prior
   learning in each fold.
2. Pick a short or long cap from that score. Try 10k vs
   50k attempts first. Score against the exact two recorded
   tuning runs, including the different final joins. Estimate
   cost from those runs for screening only. Place thresholds
   at training quantiles in 10% steps. Check a lower cap of
   2k or 5k and a higher cap of 75k or 100k as appropriate.
   For timing try 5 ms vs 20 ms with a 50k ceiling. Prefer
   the simplest rule within half a point at comparable cost.
   A policy without a correctness signal for this decision
   is particularly interesting.
3. Confirm finalists by actually running the mixed policy on
   tune, including feature and decision time. Compare uniform
   search from 10k to 50k (intermediate 15k, 20k, 25k, 30k,
   40k as needed to bracket), short deadlines and 20 ms,
   with fresh controls repeated in both orders. The main
   objective is to save 20% of solver CPU **and** summed wall
   without a loss at the same maximum per-task budget. A
   success gain requires at least 1.5 points overall on
   tune, positive at 4+ steps, at or below both costs of the
   uniform control. Separately, allow the learner to reinvest
   savings in selected tasks with a larger maximum. Require
   both cost criteria for this comparison too. Label it as an
   aggregate budget comparison. The individual cap is different.
4. Confirm strong candidates on the same excluded groups and
   the same KodCode transfer as the full teacher. Require
   positive 4+ and overall gains for a solve claim and report
   paired intervals by source. If total savings come with a
   loss of solutions report that tradeoff. A cost-only rule
   winning over prediction of late answers would weaken the
   case for learning more than a cost model. Recheck all saved
   answers. No training on tune, no tuning on dev, no locked
   test. Keep raw logs and pilots under the same
   `checkpoints/traced-open-20261220/` directory.

## When to stop on tune

**The first decision rule does not clearly beat a simpler
choice.** Each gate compares a prediction from shown examples
to the corresponding quantile in earlier training searches
that reached 90% of the short cap. A high score buys the full
search. On tune, among candidate splits between 10k and 50k
attempts, predicting success on all tasks using the held-out
training logs preserves 73.88% and 64.60% at 4+ steps. It
uses 8.70 vs 10.76 solver CPU seconds and 10.65 vs 13.32
summed wall. This falls just short of the CPU requirement.
Predicting late submission per cost gets the same rate at
9.23 CPU seconds, predicted cost alone at 8.97 and size
alone at 9.62. A random score gives 73.54%. The actual
mixed runs reproduce all the paths from the appropriate
short or long uniform runs. A concurrent replay affected
the clock. Independent grading found no disagreement.

For the additional screens use the two real search logs at
the chosen caps. A submission predictor trained without grades
on the price-only stream looks promising when cutting the
lowest training decile to 2k attempts and keeping 50k for the
rest. The simulation retains 73.88% with 26.0% lower cost on
the less favorable clock. At a 100k ceiling simple size or
cost matches the 75.26% control even where the submission
predictor only gets 74.57%. These are selected estimates on
tune. Confirm 2k vs 50k, the larger caps, and 5 vs 20 ms
with actual gated solves. Price the decision inside search.
Include an ordinary grade-free classifier for whether a late
answer exists, a random choice, predicted cost alone and size.
A rule that needs supervised results from other folds cannot
be used inside one of those folds without fresh training.

Evidence `launch/{effort.py,effort-pilot.sh,learning-controls.sh,learning-resume.sh,stat-fit.sh}`,
`efi-*.json`, `audit-efi.json`, `eff-sim-*.json` and
`sim*-*.json` in the experiment folder.

## Measuring the stopping decision on tune

**At 50k the ungraded predictor saves more than 20%, but
this does not hold at every budget.** Use 2k attempts on
low-scoring tasks. The first predictor keeps all but the
bottom 10% of training scores for an answer per unit
predicted cost. The second keeps all but the bottom 20%
of predicted answer scores, ignoring cost. Both are
trained on the first ungraded stream. Values in the CPU
and wall columns are summed solve seconds at 50k, averaged
across the two run orders.

| Stop rule | 5 vs 20 ms | 50k | CPU s | Wall s | 75k | 100k |
|---|---:|---:|---:|---:|---:|---:|
| Always continue | 69.59% | 73.88% | 8.13 | 8.57 | 74.57% | 75.26% |
| Answer per cost | 68.21% | 73.88% | 6.04 | 6.41 | 74.23% | 74.57% |
| Answer | 68.04% | 73.88% | 6.00 | 6.33 | 74.23% | 74.57% |
| Smaller problem | 68.90% | 73.88% | 6.76 | 7.12 | 74.57% | 75.26% |
| Lower predicted cost | 68.04% | 73.54% | 5.88 | 6.22 | 73.88% | 74.57% |
| Random | — | 72.51% | 5.89 | 6.21 | — | — |

All 50k rows except predicted cost and random give 64.60%
on 4+ steps. The best supervised predictor saves similar
work, 5.93 CPU and 6.26 wall seconds at 50k. Decision time
is included. Under fixed attempts, every path matches
the appropriate uniform run. No late answer counted.
All regrades agree. See `launch/{effort-confirm.sh,effort2.py}`,
`efr-*.json` and `audit-efr.json` in the same folder.

Confirm the two answer predictors and simple size on
excluded training groups at 50k, 75k and 20 ms, also the
simpler answer predictor and size at 100k. Include cost
and random at 50k. Fit only from the stream inside each
fold and remove the unused grade targets entirely. A change
in solve rate matters even if there is a large cost saving.
Do not choose a rule from dev.

## Confirmation on excluded groups

**Early stopping loses useful solutions.** The [comparison](../reports/traced-open-search-20261220/stopping.png)
includes the earlier [operation filter](traced-expression-grammar.md#a-lighter-filter-on-held-out-groups)
for context. Only the filter uses verified programs to choose which work to skip.
Its dev tradeoff is less favorable than on these groups.
 Predicting which
tasks will yield an answer later did not protect accuracy.
The task-size control also failed on held-out groups, despite
preserving the 100k result on tune. Retrain only on each
fold's earlier price-only stream. The fitting script omits
all correctness targets. Timings include the decision.

| Rule | 20 ms | 50k | 4+ at 50k | 50k CPU s | 50k wall s | 75k | 100k |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always continue | 71.02% | 75.69% | 60.96% | 54.85 | 59.29 | 76.23% | 76.38% |
| Answer per cost | 69.85% | 74.38% | 58.85% | 44.19 | 47.12 | 74.77% | — |
| Answer | 69.61% | 74.18% | 58.71% | 40.31 | 42.63 | 74.48% | 74.57% |
| Smaller problem | 68.58% | 73.55% | 56.74% | 41.63 | 43.84 | 73.94% | 74.09% |
| Lower predicted cost | — | 74.53% | 59.13% | 45.94 | 48.34 | — | — |
| Random | — | 74.09% | 58.43% | 45.09 | 47.34 | — | — |

At 50k, predicting answers saves 26.50% CPU and 28.09%
summed wall, but loses 1.51 points [1.01, 2.05]. Random scheduling is only
0.10 points worse [−0.81, 0.62] with somewhat higher cost.
Raising the long cap to 75k uses 7.42% less CPU and 10.24%
less wall than uniform 50k but still loses 1.22
[0.64, 1.83]. Predicting the answer per cost at 75k loses
0.93 [0.35, 1.52] despite costing slightly more. On
KodCode transfer both rules give 85.35% vs 86.76% with
fixed limits at 50k. No reason to test on dev.

All accounting and regrade checks passed. No answer past its
selected deadline received credit. See
`launch/{stopping-transfer.sh,effblind.py,pairfold.py,plot-stopping.py}`,
`ge*-*.json`, `eff*-online-2.npz`, `ge-grouped.json`
and `audit-ge*.json` in the same folder.

## Learn which misses deserve another try from earlier rounds

### Before using progress to allocate work, 2026-12-26 Pacific

The earlier rule saw the initial problem. Now let the
solver see the **work it actually did** on this problem.
Each pass of the [practice schedules](traced-counterexample-teacher.md#before-confirmation-on-excluded-training-sources)
records how far it got and whether another pass found
an answer. This makes a lesson out of a failure even
when the first search produces no program. Transfer
that lesson from practice to a batch of new problems.
The idea comes from [conditioning restart policies on observations during search](https://www.cs.cornell.edu/gomes/pdf/2002_kautz_aaai_iaai_dynamic.pdf).
Here the restart is deterministic with a larger allowance.

* On the excluded training groups use the student with
  a 50k last pass. On its own practice data look at
  misses at the first 50k pass and whether the next
  100k pass returns any answer. Repeat with the 2k,
  48k, 50k student, using its very different first
  two rounds. The library, price learner and allocation
  rule must all exclude the groups being evaluated.
  The new predictor needs no grades, input features,
  action names or further training searches.
* Use CPU per attempt, values retained per attempt,
  executions per attempt and last priority reached.
  Log transform and standardize the features within
  each batch of misses to transfer across budgets.
  Use logistic regression and linear regression on
  log cost per allowed attempt, both with penalty 16.
  Rank by predicted submission probability divided by
  predicted cost. Compare to probability alone, predicted
  cost alone, observed speed, retained fraction and
  random order. Check supervised success too. Predict
  a positive gain over speed alone. A trained score
  has to beat the simpler controls to credit learning.
* Use the existing 50k first submissions of each student.
  Never replace an answer. Retry only misses at 400k
  against uniform 200k for the main comparison and 800k
  against uniform 400k for the brief curriculum. Also
  test 10k followed by 100k against uniform 50k where
  available. Charge **both** searches in full on every
  retry. Check how often accepting the early answer helps
  or harms. Compute an upper bound using the true outcome
  of each retry to omit sterile work.
* First simulate on archived calls. Within each deployment
  batch, keep the longest prefix in rank order fitting
  both summed solver CPU and summed solver wall in the
  control. Also look at 80% of that budget. This is an
  opportunity estimate with known budgets. The random
  baseline can spend the whole balance in expectation.
  Report changes overall and at 4+, paired intervals by
  source conditional on the schedules, and the effect
  of reversing tied positions.
* Continue to an actual batch comparison for a gain of
  at least half a point with a gain at 4+, or retaining
  accuracy within 0.25 points overall and 0.5 at 4+ at
  the lower budget. Compare to simply trying again,
  charging scheduling, learning, grading, loading and
  idle workers to CPU and elapsed as appropriate.
  Require a positive lower paired 95% bound and better
  4+ within both measured budgets for a solve claim.
  Keep dev and locked test out.

See `checkpoints/learning-value-20261221/`, prefix `retry`.

### Trying again only on misses leaves little to allocate

**Even perfect knowledge of which retries will succeed
can gain at most 0.34 points in the primary comparison.**
After a 50k first search, retrying every miss at 400k
scores 77.20%. Keeping the first answer whenever possible
means that no selection of these retries can do better.
The uniform 200k reference already gets 76.86%. Taking
the early answer gains 0.19% of requests but loses 0.34%.
Under the brief practice schedule even all retries at
800k give 76.62% against 76.67% for uniform 400k.

| Rule | Main | Brief practice | Main at 80% | Brief at 80% |
| --- | ---: | ---: | ---: | ---: |
| Submit probability per predicted cost | 76.72% | 76.13% | 76.42% | 75.99% |
| Verified success per predicted cost | 76.72% | 76.13% | 76.42% | 75.84% |
| Observed speed | 76.77% | 76.18% | 76.47% | 75.89% |
| Random in expectation | 76.51% | 75.92% | 76.21% | 75.58% |

The main rule retries 71.07% of misses and trails speed by
0.05 points [−0.25, 0.15]. At 80% it falls 0.44 points
below uniform overall and 0.98 on 4+. Neither curriculum
passes. Reversing tie order changed no rates. This is
a replay using the two summed solver clocks. No claim
about live savings. See `launch/retry.py`, `retry50.json`
and the [schedule evidence](traced-counterexample-teacher.md#one-pass-and-a-larger-deployment-on-excluded-sources).
The 10k sensitivity follows below.

### Shorter first searches increase the loss

![Allocation after a miss](../reports/learning-value-20261221/retry-misses.png)

**Stop this rule.** With 10k followed by 100k, the
learned policy reaches 74.53% against 75.55% at uniform
50k. The change is −1.02 points [−1.67, −0.38], −1.97
on longer programs. For the brief curriculum it gets
73.65% vs 74.57%, −0.93 points [−1.57, −0.33], −2.11
on longer programs. Speed alone ties both estimates.
Reducing the budget to 80% loses a further 0.73 and 0.58
points respectively. Reversing ties changes no score.

Keeping a 10k fit can cost more than successful retries
recover. In the primary comparison, taking early answers
helps on 0.10% of requests and hurts on 0.83%. Even free
successful retries can then only tie the control. This
bounds this particular pair of searches and the rule of
never revisiting an answer. See `retry10.json` and
`retry10-test.log`.

## Monitor progress before committing to more search

The previous stopping rules saw only the request.
With the first forward results already computed we
can ask which goals have begun to look achievable.
[Online prediction of solver runtime](https://arxiv.org/abs/0903.0695)
and [monitoring anytime algorithms](https://ijcai.org/proceedings/2018/208)
motivate using what search actually did. Our question
is whether this can preserve accuracy at lower cost,
including the value of a cheap backward pass on a
partial chart.

**One decision, no restart.** At the point where
ordinary forward search would stop at a fifth of
the limit, choose whether to continue or finish
now. In either case give 10% of the chosen limit
to backward operations. No new answer selection,
early join or discarded computation. A finished
solution stays finished.

* Instrument the first 100k verified practice pass
  of the [brief learner](traced-counterexample-teacher.md#reinvesting-practice-savings-on-traced-dev)
  restricted to mine. Reach the decision without
  actually stopping. Reproduce the archived answers
  and attempts. From searches that reach it collect
  the price layer, retained and pending candidates,
  executed calls, and the number and fraction of
  visible examples matched by partially successful
  computations already in the chart. Compare match
  statistics against a cyclically shifted target.
  Include the size and diversity of visible inputs
  and outputs. Exclude timing from the primary
  features.
* Predict the probability of a correct submission
  by the end with ridge logistic regression. Divide
  by the estimated price per unit of further search,
  fitting log CPU per attempt on the same observations.
  Stop on the bottom third of the practice score
  distribution. Also screen the bottom half and
  two thirds. Compare dropping the cost denominator,
  dropping goal matches, using only request features,
  predicting cost alone and continuing at random
  in expectation. Check the effect of using a
  submission as reward without its grade, and
  of predicting successful forward solutions alone.
  As a diagnostic only, use paired 20k and 100k
  practice outcomes to predict **incremental**
  benefit. That signal costs another practice job.
* First use the ordinary frozen policy on train
  tune at 20k, 50k and 100k. Simulate each decision
  with its exact two outcomes, counting CPU and wall
  summed over solves. Check a forced short vs the
  ordinary short and a monitored full vs ordinary
  full. Verify all grades. Also measure an oracle
  using grades to bound the available gain. The
  simulation measures promise only.
* Predict that the progress signal makes it possible
  to preserve the 100k rate while saving 20% of
  search. Advance if within a quarter point of the
  100k reference with at least 20% saved on both
  clocks or at least half a point better than 50k
  within both costs, with at most half a point lost
  on 4+. Take the primary first, otherwise the
  simplest passing rule. Require at least half a
  point over the request control at matched cost
  for a claim about progress. Time the live rule
  with practice charged on excluded training groups
  before drawing a conclusion. Keep dev and locked
  test closed. Evidence under
  `checkpoints/learning-value-20261221/`, prefix
  `pg`. 2026-12-26 Pacific.

## Visible progress did not identify profitable continuations

**Keep a uniform limit.** The primary rule paid for
more work on the wrong problems. In the simulation
it cost 10.27% less solver CPU and 10.20% less
summed wall than 50k. It lost 1.37 points overall
and 3.54 on 4+. No fitted rule passed either screen,
even before charging for fitting and measurement.

| Train tune rule | Solve | 4+ | CPU vs 100k | Wall vs 100k |
|---|---:|---:|---:|---:|
| Stop at 20k | 72.85% | 61.95% | −67.72% | −67.27% |
| Uniform 50k | 74.57% | 66.37% | −41.08% | −41.01% |
| Uniform 100k | 74.91% | 67.26% | — | — |
| Progress and cost | 73.20% | 62.83% | −47.14% | −47.03% |
| Work and request, no matches | 73.54% | 63.72% | −35.40% | −35.32% |
| Request only | 73.88% | 64.60% | −30.63% | −30.62% |
| Predict incremental benefit | 73.54% | 63.72% | −45.19% | −45.12% |
| Random third in expectation | 74.23% | 65.49% | −22.71% | −22.68% |
| Choose with both grades known | 75.26% | 68.14% | −65.44% | −65.32% |

Each learned rule above uses its lower practice
tertile. The evolving search is a distribution shift.
36.24% of practice reached the checkpoint,
but only 19.24% of tune using the resulting fit.
The primary rule stopped 48.21% of the latter,
well above the 33.33% target and different from
the random control. Forecasting the improvement
itself required another 20k practice search and
still lost to 50k. The oracle picks the shorter
route on a tie and pays only for the route selected.

The monitor preserved the original 100k practice
decisions and both stock endings on tune, including
attempts. The snapshots agreed before either
decision. Every grade replayed. Timings are
estimated from the two ordinary solver histories
on one practice order. See `launch/monitor.py`,
`launch/monitor-src/`, `launch/pglive.py`,
`launch/pgcore.py`, `launch/pggrid.py`,
`monitoring-compute.log` and `pg-results.json`.
2026-12-26 Pacific.

## Before using the likelihood of the next computation

**Can prices learned to solve one problem also
allocate search across problems?** A search that
has used 90k forward attempts might still be
considering quite likely programs. Another could
have exhausted all its cheap options. The price
of the next work is already available. Borrow
the idea of comparing the cost of search with
a learned probability from [Orseau and Lelis](https://arxiv.org/abs/2103.11505).
Here the decisions are across requests. A price
is only a proxy for surprisal because input copies
have fixed cost and the engine rounds prices, merges
equal columns and runs a backward pass.

* First check the opportunity at a larger budget
  than the [previous monitor](#monitor-progress-before-committing-to-more-search).
  Keep the [one-pass fits and histories](traced-fitting-search-prices.md#the-public-fit-preserves-submissions-and-cuts-elapsed-time)
  from `d28aw` on excluded training sources.
  Compare 100k to 400k on the same solver,
  including both endings. Recover the decision
  point by running the ordinary solver with
  just the first 90k forward attempts. Recheck
  against the archived early finishes and the
  forward limit on both routes. The remaining
  requests can now finish at 100k including
  10% backward work or use the longer route.
  No answer or score from a join can enter
  the decision. Keep the prefix only once
  in the simulation. Check how much CPU goes
  to misses and to mistaken submissions.
* Rank remaining requests by the current
  forward price C, preferring lower values.
  Compare the price adjusted for cost
  C + 2 log T, where T is CPU spent in
  the prefix. Also compare T alone, the
  opposite price ordering, fewest executed
  calls and uniform random selection in
  expectation. Split ties uniformly. Extend
  25%, 50% or 75% of survivors in each fold
  and compare against always extending those
  for which the gain is positive, an optimistic
  ceiling with no charge for prediction.
  Include losses when the longer route changes
  a correct shorter answer.
* Use the medians across repeat searches of
  total search CPU and summed time, giving
  every request full weight. Screen against
  each **uniform** archived cap between 100k
  and 400k. Also compare against a randomized
  mix of uniform caps. For the latter take
  the best solve rate affordable on both clocks
  from any pair of caps. None of these are
  live timings of adaptive search. The ranking
  uses the other requests' prefix scores even
  when their outcomes are unknown.
* Predict an advantage over random allocation
  from C and larger savings with T. Continue
  if either beats the matched mixture by at
  least 0.25 points with no loss at 4+, or
  preserves 400k solves with 10% cheaper
  search on both clocks. Check whether the
  gain survives T alone before crediting the
  learned prices. Only consider deployment
  after fixing thresholds outside the scoring
  sources, timing live jobs with training
  and covering both total CPU and elapsed
  with the controls. No dev or locked test.
  Prefix `d28bw` in
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Cheap executions identify better extensions than the next price

**Try measuring work directly.** The next
program's learned price did poorly. Extending
the cheapest 25% of remaining searches by
**number of executions** gave 76.33% against
75.91% using the best mix of fixed budgets on
both search clocks. The difference is +0.42
points [0.11, 0.79] by generating program with
the selected weights held fixed. At 4+ it gave
62.36% versus 61.88%. This is a screening result
selected among several comparisons.

| Excluded sources | Solve | 4+ | Wrong | CPU vs 400k | Summed time vs 400k | Gain over matched mix, points |
|---|---:|---:|---:|---:|---:|---:|
| 100k | 75.74% | 61.52% | 17.29% | 35.04% | 35.11% | |
| 125k | 75.89% | 61.94% | 17.54% | 41.40% | 41.49% | |
| 200k | 76.38% | 62.92% | 18.02% | 59.06% | 59.14% | |
| 400k | 77.30% | 64.04% | 18.07% | 100.00% | 100.00% | |
| Extend 25% by lowest next price | 76.12% | 61.77% | 17.49% | 46.63% | 46.68% | +0.07 |
| Extend 25% by price adjusted for CPU | 76.07% | 61.66% | 17.51% | 44.11% | 44.17% | +0.09 |
| Extend 25% by lowest CPU | 76.08% | 61.94% | 17.41% | 42.24% | 42.30% | +0.15 |
| Extend 25% by fewest executions | 76.33% | 62.36% | 17.24% | 41.27% | 41.33% | +0.42 |
| Extend 50% by fewest executions | 76.57% | 62.92% | 17.46% | 54.50% | 54.55% | +0.32 |
| Extend 75% by fewest executions | 76.96% | 63.62% | 17.68% | 71.32% | 71.35% | +0.31 |
| Extend 75% by lowest CPU | 76.99% | 63.62% | 17.87% | 70.61% | 70.71% | +0.36 |
| Perfect information | 77.35% | 64.04% | 16.71% | 39.06% | 39.14% | +1.50 |

* At 100k unanswered requests consume 42.15%
  of search CPU, incorrect answers 20.74%.
  At 400k they consume 39.14% and 24.73%.
  These are separate medians over orders.
  15.15% of requests reached the decision.
  Always extending adds solves on 1.61% and
  costs solves on 0.05% of all requests.
* The cheapest 25% by executions capture
  36.36% of the additional solves. Extending
  25% uniformly gets 76.13% while consuming
  51.25% of 400k CPU. The reverse price gives
  76.15% at 52.60%. The largest gain over the
  matched mix from adjusting price for CPU is
  0.12 points. Pricing a candidate for one
  request gives little evidence about how to
  prioritize that request over others.
* Every prefix matched the corresponding
  early solutions and the remaining routes
  spent at least that much forward work.
  Independent grading passed. The initial
  script assumed disabled refinement would
  be present in the config. Resumed treating
  the omitted flag as false. The comparison
  uses search clocks from the archived routes,
  with no charge for the diagnostic replays.
  It requires the batch to set a threshold.
  There is no live or whole-job claim here.

[Figure](../reports/learning-value-20261221/extend-by-work.png).
See `launch/d28bwprefix2.py`, `launch/d28bwcompare.py`,
`d28bw.log`, `d28bwprefix2.log`, `d28bw-prefix.json`
and `d28bw-results.json`. 2026-12-29 Pacific.

## Before learning an execution allowance from practice

**Decide on one request at a time.** The rule
above needs observations on evaluation requests
other than the one being answered. Replace it
with a threshold from the very first search in
practice, before fitting prices or adding functions.

* Primary rule. Use the 25th percentile of
  executions on the practice requests still
  unfinished after 90k forward attempts. Compare
  to a threshold available from the same practice
  run without any recording change, the 25th
  percentile of **final** executions including
  joins on requests that used their full forward
  allowance. Use the lower empirical quantile.
  At or below that threshold, extend the search
  from 100k to 400k. Keep the original policy,
  search prefix and backward fraction. Repeat
  at the median and 75th percentile to check
  sensitivity to distribution shift.
* As a fixed baseline allow one actual execution
  per proposal, independent of practice. Compare
  to extending a random fraction in expectation,
  with the same matched mixture as before. Try
  a threshold on prefix CPU at the same quantiles.
  Learn every threshold on the complement of each
  scoring source. Estimate the prefix observations
  once per mining request from a common forward
  replay, checking the original fit-independent
  practice logs. Do not charge another search
  just to record a statistic. A live timing study
  must record it in place. Give uncertainty by
  resampling the generating programs with the
  rules and comparisons held fixed.
* I expect a shift from practice to deployment.
  Require a gain of 0.20 points over the best
  uniform mixture with no loss on 4+, or no
  overall loss relative to 400k with 10% CPU
  and time savings for a live comparison.
  Prefer final counts if they satisfy the screen
  and their gain is within 0.10 points of
  recording the prefix. Include the fixed rule
  if competitive, whether or not practice helps.
  A live comparison must cover the cost of
  learning and scheduling and avoid using
  information from future requests. No dev
  or test. Prefix `d28bx`. 2026-12-29 Pacific.

## A threshold from a cheaper policy survives the change in workload

**Take the lower quartile of final execution
counts into live timing.** Its threshold extends
33.44% of unfinished searches. It gets 76.38%
against 76.01% with the best mix of uniform
allocations, a gain of 0.36 points [0.02, 0.75]
before rounding. At 4+ the comparison is
62.36% against 62.11%. A random extension
at the same fraction gets 76.27% and uses
more CPU. No second pass over training requests
is needed to learn the threshold.

| Earlier practice statistic | Extend | Solve | 4+ | Wrong | CPU vs 400k | Matched solve | Difference, points |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prefix executions, 25% | 9.97% | 75.99% | 61.80% | 17.34% | 36.58% | 75.78% | +0.20 |
| Prefix executions, 50% | 17.36% | 76.08% | 62.08% | 17.34% | 39.31% | 75.86% | +0.23 |
| Prefix executions, 75% | 36.01% | 76.38% | 62.36% | 17.34% | 46.54% | 76.05% | +0.33 |
| Final executions, 25% | 33.44% | 76.38% | 62.36% | 17.29% | 45.25% | 76.01% | +0.36 |
| Final executions, 50% | 64.95% | 76.81% | 63.34% | 17.63% | 63.87% | 76.48% | +0.33 |
| Final executions, 75% | 84.24% | 77.16% | 64.04% | 17.83% | 79.35% | 76.83% | +0.32 |
| Prefix CPU, 25% | 10.72% | 75.84% | 61.56% | 17.32% | 37.46% | 75.80% | +0.04 |
| Prefix CPU, 50% | 22.19% | 76.07% | 61.94% | 17.37% | 41.23% | 75.91% | +0.16 |
| Prefix CPU, 75% | 45.87% | 76.46% | 62.45% | 17.57% | 51.49% | 76.18% | +0.28 |
| One execution per attempt | 91.00% | 77.16% | 64.04% | 18.02% | 87.72% | 77.02% | +0.13 |

* The original 25% threshold on forward
  calls extends only 9.97% after learning.
  Its unrounded gain of 0.203 points barely
  passes the screen. Including backward work
  in the practice statistic raises the
  threshold. It now spans 44.8–45.8% of
  one execution per forward attempt across
  the fits. The scoring decision still uses
  only the prefix of the current request.
* Registration, replay and selection all
  use the same excluded-source comparisons
  as the previous screen. Intervals condition
  on these choices. The fixed rule trails
  the upper quartile of final counts on cost
  with the same solves. A simple fixed
  fraction closer to the learned policy is
  an important control. It would now be
  informed by these results.
* Replaying the common practice prefix agreed
  with every earlier answer at that point.
  Every remaining request spent its forward
  allowance. Verified the separate training
  archives and independent grades.

[Figure](../reports/learning-value-20261221/practice-cutoff.png).
See `launch/d28bxpractice.py`, `launch/d28bxcompare.py`,
`d28bx-practice.json` and `d28bx-results.json`.
2026-12-29 Pacific.

## Before paying for the live allocation

Use a single live search. If the forward pass
would stop at 90k attempts, compare its actual
executions with the lower quartile of final
executions in practice, restricted to searches
that used the full forward allowance. Use the
lower empirical quantile. If at or under this
threshold, keep the search open to 360k and
raise the backward reserve to 40k. Otherwise
keep the 10k reserve and end as usual. A
success before the decision is final. Pay for
all search including unused results, with
verification and grading unchanged.

* Reuse the [identical one-pass training jobs](traced-fitting-search-prices.md#the-public-fit-preserves-submissions-and-cuts-elapsed-time)
  for practice and the full PCG fit, charging
  both to every solver. Include deriving the
  cutoff and every input read needed by the
  scheduler in the job. Compare against fixed
  per-request limits of 100k, 125k, 150k, 175k
  and 200k. Include a simple half-execution per
  attempt threshold chosen after seeing the
  range of the practice thresholds. The simpler
  control does not need to read a history.
  Check extension on every request that reaches
  the threshold against its original submission,
  attempt count, work and grade. Verify the
  no-extension and always-extend extremes and
  independently grade each return.
* Use separate warm-build processes for the
  three excluded folds in rotated orders.
  Aggregate CPU and elapsed over folds, take the
  medians separately over orders and inspect
  every paired rotation. Keep practice and fit
  in each total. Report peak per-request attempt
  caps. This is a comparison of total costs.
  A request can individually cost more.
* Predict better solve rate than ordinary 150k
  at lower cost. Report the strongest fixed
  search within the measured bill, the first
  fixed budget covering both clocks and the
  best mix of any two uniform caps affordable
  on both median clocks. If the first covering
  budget is over 200k try 250k then 400k. Give
  intervals by source against both the covering
  control and the mixture. Resample with fixed
  allocation and mixture weights. Do not claim
  timing uncertainty is in these intervals.
* Proceed to a frozen public comparison if
  the median bill fits at 150k with higher
  solve rate and no 4+ loss there, or for
  a positive 95% lower bound versus the mix
  with no 4+ loss. If the half rule works
  as well at covered cost, keep the simpler
  scheduler. Credit earlier experience only
  for gains over fixed rules. Keep dev and
  locked test closed for now. Prefix `d28by`.
  2026-12-29 Pacific.

## The live scheduler fits the 150k budget by a narrow margin

**Try a public reproduction.** Charging the
entire job, extending only cheap searches
raises 76.04% to 76.38% while using 1.45%
less CPU and 0.10% less elapsed time than
150k. This is only +0.34 points [−0.05, 0.78]
against that fixed solver. Extending 33.44%
of the unfinished searches means extending
5.07% of all requests. That raises attempts
by 14.73% and cuts actual executions by 6.98%
against 150k.

| Excluded sources | Solve | 4+ | Wrong | CPU s | Elapsed s | CPU vs 150k | Elapsed vs 150k |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform 100k | 75.74% | 61.52% | 17.29% | 206.18 | 32.55 | −7.36% | −6.22% |
| Uniform 125k | 75.89% | 61.94% | 17.54% | 213.92 | 33.58 | −3.88% | −3.27% |
| Uniform 150k | 76.04% | 62.22% | 17.73% | 222.57 | 34.71 | +0.00% | +0.00% |
| Uniform 175k | 76.13% | 62.36% | 17.97% | 229.82 | 35.80 | +3.26% | +3.13% |
| Uniform 200k | 76.38% | 62.92% | 18.02% | 238.91 | 37.00 | +7.34% | +6.60% |
| Lower quartile from practice | 76.38% | 62.36% | 17.29% | 219.34 | 34.68 | −1.45% | −0.10% |
| Fixed half | 76.47% | 62.64% | 17.39% | 225.80 | 35.41 | +1.45% | +2.02% |

* The largest affordable uniform cap is 125k.
  The first to cover the adaptive solver on
  both clocks is 150k. It covers every order.
  The CPU savings in order are 1.78%, 1.35%
  and 1.45%. Elapsed savings are just 0.71%,
  0.34% and 0.10%. The best affordable mix
  gives 200k to 40.21% and 100k to the rest
  in expectation. Against that 76.00% the gain
  is 0.38 points [0.04, 0.76], with +0.28
  [−0.29, 0.91] at 4+. The intervals are
  paired by source, conditional on the measured
  clocks and the chosen comparisons. The
  repeated timing orders reuse the same requests.
* The simple half rule extends 42.12% of the
  unfinished searches and gains 0.10 points
  over the learned cutoff. It misses the 150k
  budget in every order. Against the 175k
  control which covers it, the estimate is
  +0.34 [−0.10, 0.79]. Against its own
  affordable mixture it gains 0.35
  [−0.04, 0.78]. Both cutoffs give similar
  improvements for their cost. These results
  support allocating by work. They do not
  establish an advantage from learning the
  cutoff over a suitable fixed choice.
* The ordinary 100k search keeps its backward
  reserve unless the cutoff permits the larger
  job. There is no restart. The decision uses
  no other deployment requests and is identical
  to replay. Short, long and equality boundary
  tests passed. Verified prefix counts, attempts,
  submitted programs, terminations and grades
  against their selected routes, then graded
  independently. The threshold calculation,
  including reading the earlier history, is
  in the timed process. Training is shared and
  charged in every column.

[Figure](../reports/learning-value-20261221/live-allowance.png).
See `launch/d28bysrc.py`, `launch/d28bylive.py`,
`launch/d28bycell.sh`, `launch/d28bygrid.py`,
`launch/d28byscore.py`, `d28bysmoke.log`,
`d28by-bills.json` and `d28by-results.json`.
2026-12-29 Pacific.

## Before a public reproduction of the live allocation

Add an opt-in extension to the ordinary solver.
Keep the default untouched. Allow a larger
maximum and a practice history, with the
lower-quartile rule fixed above. Calculate the
forward allowance at each limit using the same
join fraction. Compare at 100k plus a possible
extension to 400k against fixed 100k, 125k,
150k, 175k, 200k and the half-execution
baseline at 100k with the same extension.
Recheck recorded work against the old program,
every scheduled route against its direct run,
every grade independently. Rebuild an ordinary
fit at least once and verify it against the old
fit. Charge all training, the scheduler and
deployment. Use the same warm-build protocol
with rotating orders, source pairing and best
mixture as the pilot.

* Predict the same choices. Measure both
  clocks again. Decide whether 150k covers
  adaptive search with the new implementation.
  If it does, carry both the controls and
  the rule to a separately timed frozen comparison
  on reused dev. If costs cross, report that
  and require both a positive paired lower
  bound vs the best matched mixture and no
  4+ loss before spending any dev.
* Retain this as an experimental option only.
  The cutoff is learned from earlier requests,
  the test of what calibration adds compares
  to a fixed rule informed by the experiments.
  Use explicit labels for evidence on policy
  quality, timing and solve rate. Individual
  request costs vary. No locked test.
  Prefix `d28bz`. 2026-12-29 Pacific.

## Public allocation reproduces the choices but misses budget in one order

**Carry both rules to a frozen comparison.** The
[public command](../docs/GUIDE.md#give-inexpensive-searches-more-attempts)
at the practice cutoff reproduced the pilot's
76.38% against 76.04% at 150k. The difference
was +0.34 points [−0.05, 0.78] and +0.14
[−0.56, 0.86] at 4+. Median CPU fell 1.56% and
elapsed 0.50%. In the last rotation costs rose
0.60% and 1.48%. The first two saved 1.82% and
1.39% on CPU, 0.50% and 0.40% on elapsed.

| Excluded sources | Solve | 4+ | Wrong | CPU s | Elapsed s | CPU vs 150k | Elapsed vs 150k |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform 100k | 75.74% | 61.52% | 17.29% | 197.98 | 31.22 | −8.29% | −7.09% |
| Uniform 125k | 75.89% | 61.94% | 17.54% | 207.01 | 32.41 | −4.11% | −3.55% |
| Uniform 150k | 76.04% | 62.22% | 17.73% | 215.89 | 33.60 | +0.00% | +0.00% |
| Uniform 175k | 76.13% | 62.36% | 17.97% | 223.12 | 34.56 | +3.35% | +2.88% |
| Uniform 200k | 76.38% | 62.92% | 18.02% | 231.09 | 35.62 | +7.04% | +6.02% |
| Lower quartile from practice | 76.38% | 62.36% | 17.29% | 212.52 | 33.43 | −1.56% | −0.50% |
| Fixed half | 76.47% | 62.64% | 17.39% | 218.65 | 34.23 | +1.28% | +1.88% |

* From the lower quartile of work in practice,
  5.07% of requests received extensions. The
  best affordable fixed search was 125k. Giving
  43.91% of requests 200k and the rest 100k in
  expectation reached 76.02%, the best affordable
  mixture. That leaves +0.36 [0.01, 0.74] overall
  and +0.23 [−0.36, 0.85] at 4+. The intervals
  condition on the measured costs and choices and
  pair by source. The pilot used the same requests.
* The fixed threshold extended 6.38% of requests
  and exceeded 150k in every order. It gained
  0.34 [−0.10, 0.79] over the first covering
  cap of 175k and 0.34 [−0.06, 0.77] over its
  best affordable mixture. There is still no
  clear advantage to learning a cutoff.
* Each repeat paid for fresh practice and an
  identical learned vocabulary and weights.
  Every prefix count, extension decision, attempt
  count, submission and grade matched its reference.
  Independent grading agreed. The first summary
  tried the pilot's field for reaching the cutoff.
  Recomputed it from the public prefix count being
  present, preserving every timing and grade.

[Figure](../reports/learning-value-20261221/public-allowance.png).
See `d28bz-bills.json`, `d28bz-results.json`,
`d28bz.log`, `d28bzscore.log`, `d28bzcheck.log`,
`launch/d28bzprobe.py`, `launch/d28bzgrid.py`
and `launch/d28bzscore.py`. 2026-12-29 Pacific.

## Before testing the frozen scheduler on traced dev

**Transfer without changing either threshold.**
Use the public command at the same 100k initial
budget, reaching 400k only for cheap prefixes.
Use either the lower quartile of final executions
on earlier practice requests that used the full
forward budget, or the fixed half rule. Refit
on the full mining portion without tune. Use
the PCG solver, selective verification in practice,
96 functions, both scheduling options, caching,
lifted words and 10% backward reserve. No new
features, thresholds or alternatives after seeing
the dev result. This dev set has been used before.

* Price a training job and one deployment in
  each of three rotated orders, with builds warm
  and jobs in fresh processes. Sum CPU, take
  elapsed for each command including the read of
  the practice history, and report the medians
  and variation across orders. Regrade separately.
  Run uniform 100k, 125k, 150k, 175k, 200k, 250k
  and 400k for timing and the same fixed-budget
  mixtures. Check every route against its
  uninterrupted search, and the original programs
  at the two previously checked limits.
* Primary comparison is the learned cutoff against
  150k. Expect higher solve at comparable total
  cost. Report the first measured cap covering
  both clocks, affordable fixed search and the
  strongest two-cap mixture within both clocks.
  Pair by generating program. Require no increase
  on either median clock, no loss on 4+, and
  positive lower 95% bounds over the 150k control
  and the matched mixture before claiming a
  fixed-compute gain. Distinguish this from the
  benefit of learning a threshold, which also
  requires beating the fixed cutoff at covered
  cost. Report incorrect submissions and the
  share of requests receiving extra work.
  An individual request can use the maximum
  even when average cost is low. No locked test.
  Prefix `d28ca`. 2026-12-29 Pacific.

## The practice cutoff does not improve traced dev

**Keep uniform search as the reference.** On
reused `stack_pbe_traced_v1` dev, the cutoff
learned in practice reached 66.00% versus
66.17% at 150k. Both median clocks fell. The
solve difference was −0.17 points [−0.76, 0.35],
with 0.00 [−1.00, 1.00] on 4+. The simpler
fixed rule matched the overall solve rate at
lower cost and made more incorrect submissions.
Neither shows a reliable gain over mixing
uniform limits at matched cost.

| Reused traced dev | Solve | 4+ | Wrong | CPU s | Elapsed s | CPU vs 150k | Elapsed vs 150k |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform 100k | 65.83% | 41.00% | 19.33% | 103.49 | 16.16 | −11.07% | −9.78% |
| Uniform 125k | 65.83% | 41.00% | 20.00% | 110.59 | 17.09 | −4.97% | −4.56% |
| Uniform 150k | 66.17% | 41.33% | 20.33% | 116.37 | 17.91 | +0.00% | +0.00% |
| Uniform 175k | 66.17% | 41.33% | 20.50% | 122.08 | 18.52 | +4.91% | +3.41% |
| Uniform 200k | 66.67% | 42.33% | 21.00% | 129.22 | 19.47 | +11.04% | +8.70% |
| Uniform 250k | 67.00% | 43.00% | 20.83% | 140.22 | 21.12 | +20.50% | +17.94% |
| Uniform 400k | 67.50% | 43.67% | 22.33% | 174.59 | 26.00 | +50.03% | +45.19% |
| Lower quartile from practice | 66.00% | 41.33% | 20.00% | 111.20 | 17.31 | −4.44% | −3.36% |
| Fixed half | 66.17% | 41.67% | 20.50% | 112.55 | 17.35 | −3.28% | −3.12% |

* The practice cutoff extended 25.00% of
  unfinished searches, 6.83% of all requests.
  Relative to 150k it spent 10.70% more attempts
  on 16.17% fewer executions. CPU fell 3.91–4.86%
  and elapsed 2.21–3.73% across orders. The
  best uniform solve rate within its bill was
  65.83% at both 100k and 125k. The first cap
  covering it was 150k. A mixture giving 29.97%
  of requests 200k and the rest 100k in expectation
  reached 66.08%, leaving −0.08 [−0.43, 0.36]
  overall and −0.07 [−0.73, 0.81] on 4+.
* The fixed rule extended 29.27% of unfinished
  searches and 8.00% of all requests. Its CPU
  savings were 2.84–4.74% and elapsed savings
  1.94–4.26%. It tied 150k with an interval
  [−0.67, 0.68], gaining 0.33 [−0.73, 1.55]
  at 4+. Its best affordable mixture used
  35.22% at 200k and the rest at 100k, reaching
  66.13%. The fixed rule gained 0.04
  [−0.37, 0.55] there. These intervals pair
  by generating program at fixed choices and
  measured prices. Timing orders repeat the
  same requests. An extended search may use
  400k on an individual request.
* The full practice, learned functions, weights
  and original deployments at 100k and 400k
  reproduced. Both schedulers matched every
  direct route. Independent regrading agreed.
  No adjustment on dev. The [experimental options](../docs/GUIDE.md#give-inexpensive-searches-more-attempts)
  remain available. The locked test stayed closed.

[Figure](../reports/learning-value-20261221/frozen-allowance.png).
See `d28ca-bills.json`, `d28ca-results.json`,
`d28ca.log` and `launch/d28cagrid.py`.
2026-12-29 Pacific.

## Before transferring a rule for allocating work across machines

**Does inexpensive mean easy to execute, or is the
number of distinct states what matters?** In the
typed list language every proposed transition
already costs a primitive call. A cutoff on the
fraction that actually execute cannot distinguish
requests. Compare signals available when searching
in either language. The decision remains whether
to allow four times the original effort.

* On stack use the recorded excluded-source
  [forward checkpoints](#cheap-executions-identify-better-extensions-than-the-next-price)
  at 90k attempts, with both backward endings.
  On typed lists use both discovery streams, the
  [compact queue](traced-unfinished-requests.md#sharing-the-faster-queue-with-the-control-changes-the-conclusion),
  ordinary online price learning, three orders
  and 1,024 calls. Replay the uninterrupted search,
  recording CPU, wall, next priority and the
  number of distinct states at 256 calls. Record
  cost also at 384, 512, 640, 768 and 896. Check
  every original submission, call count and fit.
  Replay returned paths independently. In typed
  lists the target is a hit on the supplied list.
  No unseen-output grade is available there.
* Extend the 25% of unfinished searches using
  the least prefix CPU. Also compare fewer and
  more retained states, more new states per CPU
  second, lowest next priority and random
  allocation in expectation. Repeat at 50% and
  75%. Handle ties fractionally. The reference
  is the best mixture of two uniform limits
  fitting both summed solver CPU and summed wall.
  Give source-paired uncertainty conditional on
  the frozen policy histories and weights, grouping
  the typed runs by input root. Treat the changed
  goals as a sensitivity check on similar roots.
* A gain of 0.20 points with no 4+ loss over
  the matched mixture on both typed sets warrants
  learning a cutoff on earlier requests. Require
  the same result on excluded stack sources to
  call the rule transferable. Separately report
  whether it beats a cost-only decision. Prefer
  the CPU rule, then the simplest passing rule
  at the primary fraction, before alternatives.
  Include the ideal decision with hindsight to
  quantify opportunity. This first comparison
  uses the batch for quantiles and preserves
  earlier 1,024-call lessons, so it cannot show
  a live gain. A live test must pay for learning,
  use no future requests and learn new prices
  from only the resulting successes.
  No dev or test. Prefix `d28cc`. 2026-12-29 Pacific.

## A large extension fails to transfer to typed lists

**Cheap CPU helped relative to a lottery, but
the best uniform controls did better on typed
lists.** On the original goals, extending the
cheapest quarter reached 38.41%. The mix of
fixed budgets at the same measured cost gave
38.81%. With changed goals these were 36.99%
and 37.66%. On stack the corresponding solver
rates were 76.08% and 75.93%. The typed solver
executes every attempted operation, so counting
them all cannot distinguish which search to extend.

The table gives differences in percentage points
against the best mixture of fixed limits within
both summed search clocks. Each rule extends the
specified quarter of unfinished searches unless
marked as hindsight. The 95% intervals resample
sources with the fitted histories, cutoffs and
mixture weights fixed.

| Rule | Stack | Typed original | Typed changed |
|---|---:|---:|---:|
| Least CPU | +0.15 [−0.08, +0.42] | −0.40 [−0.96, +0.14] | −0.67 [−1.27, −0.07] |
| Fewest states | 0.00 [−0.30, +0.33] | −0.58 [−1.23, +0.05] | −0.33 [−1.00, +0.34] |
| Most states | +0.09 [−0.26, +0.43] | −2.43 [−3.07, −1.79] | −2.16 [−2.78, −1.55] |
| Most states per CPU second | +0.27 [+0.01, +0.57] | −0.90 [−1.43, −0.38] | −0.87 [−1.43, −0.30] |
| Lowest next price | +0.07 [−0.22, +0.38] | −1.32 [−1.91, −0.74] | −1.14 [−1.73, −0.56] |
| Random in expectation | −0.04 [−0.25, +0.15] | −1.50 [−1.90, −1.11] | −1.40 [−1.85, −0.97] |
| With hindsight | +1.50 [+1.00, +2.06] | +8.42 [+7.47, +9.39] | +8.49 [+7.55, +9.48] |

* Prioritizing searches that discovered more
  states per second gave +0.27 on stack and
  −0.90 and −0.87 on typed lists. Even the sign
  of the effect of finding few states differed
  at 4+. The fewest-state rule lost 0.62 on
  stack and gained 0.18 and 0.71 on typed lists.
  On stack the existing execution cutoff in
  replay gave +0.42 [0.11, 0.79] at a quarter.
* None of the rules cleared the bar on both
  typed streams at any tested fraction. At
  75%, lowest CPU gained 0.41 [−0.06, 0.88]
  on original goals but lost 0.13 [−0.66, 0.41]
  on changed goals. The big gap to hindsight
  suggests a different question. Does sending
  some requests straight to four times the
  original budget waste cheap intermediate gains
  on the others?
* Every typed policy update, solution and
  call count matched the original uninterrupted
  run. Independent path replay agreed. A hit
  here means agreement on the given list.
  The related goal sets reuse input roots.
  The comparison holds the original learning
  history fixed, uses batch quantiles and
  interpolates fractional ties in expectation.
  The controlling terminal exited early. The
  service finished, verified all jobs and
  recorded a successful exit.

[Figure](../reports/learning-value-20261221/cross-machine-budgets.png).
See `launch/d28cclive.py`, `launch/d28ccgrid.py`,
`launch/d28cccheck.py`, `d28cc-results.json`,
`d28cc.log` and `study-d28cc.log`.
2026-12-29 Pacific.

## Before spreading the budget over intermediate limits

Suppose the probability of success rises by
roughly the same amount for every doubling of
attempts. With cost per attempt estimated from
an early prefix, equating the expected gain per
second gives each request the same **time**.
The [marginal value principle](https://proceedings.mlr.press/v306/wan26p.html)
motivates the comparison. The logarithmic
approximation here is a hypothesis to test.

* Use the same excluded stack and typed discovery
  histories. Extend from the same checkpoints.
  Give a request with median prefix CPU twice
  its initial limit. Scale this total cap
  inversely with prefix CPU. Clip at the initial
  and maximum limits. Interpolate in expectation
  between adjacent recorded caps to avoid
  rounding a prediction into a preference for
  one limit. Calibrate medians on remaining
  requests within each order and fold. These
  batch calculations are diagnostic.
* Compare the first large jump, matching the
  expected total of assigned caps with a binary
  decision extending cheap requests. Also try
  only half the size of a log adjustment and
  the reverse direction. On stack compare the
  actual execution count to CPU. Include
  1.5 and 3 times the initial limit as checks.
  Use the best mixture of any two uniform caps
  within summed search CPU and time, pairing by
  source as above. Report changes in accuracy
  and extra computation per late success.
* Predict higher solve rate with gradual
  adjustment than a jump in both typed streams.
  Require at least +0.20 points versus matched
  uniform mixtures, no 4+ loss and lower cost
  per additional success than the jump on both
  typed streams to study a live version. Require
  the matched margin and no 4+ loss also on
  stack for a claim of transfer. Focus on the
  primary doubling. Do not pass off the chosen
  time as a learned value of a solution. The
  strongest alternative is that opportunities
  for extra successes differ across searches.
  No dev or test. Prefix `d28ce`.
  2026-12-29 Pacific.

## Spreading out the allowance helps typed lists

**Test gradual adjustments live on typed lists.**
After the same prefix, aim for twice the initial
limit on a typical search. Increase that limit
if CPU per attempt was lower than usual, reduce
it if higher. This passed the typed screen.
The primary rule missed the transfer margin
on stack, with +0.17 points against a target
of +0.20. The advantage over making a large
jump also reversed on stack.

| Replay at a nominal doubling | Stack | Typed original | Typed changed |
|---|---:|---:|---:|
| Scale inversely with CPU | 76.38% | 40.20% | 39.22% |
| Best matched mixture | 76.20% | 39.89% | 38.84% |
| Gain in points [95%] | +0.17 [−0.09, 0.45] | +0.30 [−0.04, 0.65] | +0.38 [0.01, 0.75] |
| 4+ change in points | +0.25 | +0.22 | +0.51 |
| Jump to maximum on the cheapest | 76.39% | 39.24% | 37.87% |
| CPU per additional success vs jump | +31.64% | −13.31% | −21.83% |
| Summed time per additional success vs jump | +32.03% | −13.31% | −21.83% |

* The jump matches the mean assigned allowance
  among unfinished requests, with cheaper ones
  getting the full fourfold increase. With
  intermediate allowances the changes in typed
  hits relative to this jump were +0.96 points
  [0.54, 1.39] and +1.35 [0.87, 1.82].
  Actual CPU rose 4.03% and 4.67%. Each
  method was also compared with its own best
  uniform mixture. Cost per extra success uses
  the increase over stopping at the first limit.
* Using a square root to damp the adjustment
  gained 0.28 [0.06, 0.50] and 0.52 [0.28, 0.76]
  on typed lists versus matched mixtures.
  Reversing the allocation lost 1.25 and 1.46
  points. At nominal multipliers of 1.5 and 3,
  the primary rule gained 0.44 and 0.37 points
  on original goals, 0.47 and 0.35 on changed
  goals. On stack, scaling by execution count
  instead of CPU gained 0.25 [−0.04, 0.56] at
  doubling. A large jump using counts gained 0.32.
* These are conditional replays, using batch
  medians, recorded learning histories and
  interpolated adjacent limits. Typed checkpoints
  inside ongoing searches do not pay the full
  cost of freeing the frontier. Changed goals
  share input roots. Intervals pair by source,
  with repeated orders together. The analysis
  used another logical core during the separate
  practice comparison.

[Figure](../reports/learning-value-20261221/spreading-work.png).
See `launch/d28cebase.py`, `launch/d28cegrid.py`,
`d28ce-results.json` and `d28ce.log`.
2026-12-29 Pacific.

## Before paying for a live time budget on typed lists

Does spreading work out survive its own effects
on learning? Use the [compact queue](traced-unfinished-requests.md#sharing-the-faster-queue-with-the-control-changes-the-conclusion)
and the same price updates at doubling batches.
Keep a scalar typical CPU cost for a prefix,
taking the median among previous requests
that reached a decision. Pool all earlier
batches. A request is answered before it can
change either the price model or the median.

* Check a running search at 256 primitive calls,
  counting price estimation in prefix CPU. With
  no history give 512 calls. Otherwise divide
  512 by the ratio of prefix CPU to the earlier
  median. Round to nearest call, clip to 256
  through 1,024. Use the square root of that
  ratio as a secondary rule. Make a single
  decision without saving or restarting the
  frontier. The control uses the same queue
  and learner without monitoring. Identity
  check at 1,024 against saved calls, paths
  and policies. For every schedule replay the
  returned paths independently, recompute the
  thresholds, budgets and policy snapshots.
* Rotate through both discovery streams and
  all earlier shuffles. Compare 384, 448,
  480, 512, 544 and 576 uniform calls. Extend
  the grid at 320 and 256 if needed below, and
  640, 768 then 1,024 above, for brackets.
  Count all CPU and elapsed from a cold process
  with warm code, the median across orders on
  each clock. Measure solve by a hit on the
  full supplied list. Report 4+ by certified
  distance. Group by input root with all orders
  together. The related goal sets share roots.
* Expect at least 0.20 points over a uniform
  mixture at measured cost on each stream. To
  advance, require that margin with a positive
  paired lower 95% bound, no 4+ loss and higher
  solve than the first fixed cap covering both
  median costs, on both goal sets. Check the
  sensitivity to covering every order. Report
  timing noise and disagreement between orders.
  Only credit what survives new fits. No
  traced dev or locked test. Prefix `d28cf`.
  2026-12-29 Pacific.

## The live typed learner does not clear both controls

**Keep uniform limits.** The primary rule gave
more work to cheap requests in inverse proportion
to prefix CPU. After paying for measurement,
learning and search, it lost 0.09 points against
a uniform mixture on the original goals. The
square root alternative beat the mixture on
both, but lost to a fixed limit of 512 on
changed goals. Neither met the transfer criterion.

| Live allocation | Original, inverse | Changed, inverse | Original, square root | Changed, square root |
|---|---:|---:|---:|---:|
| Solved | 39.91% | 39.22% | 40.02% | 39.18% |
| Best matched mixture | 40.00% | 38.65% | 39.49% | 38.69% |
| Gain in points [95%] | −0.09 [−0.52, 0.32] | +0.57 [0.10, 1.05] | +0.53 [0.20, 0.86] | +0.49 [0.14, 0.84] |
| 4+ solve | 8.70% | 8.33% | 8.84% | 7.95% |
| 4+ gain in points | −0.05 | +0.86 | +0.58 | +0.43 |
| First covering cap | 544 | 512 | 480 | 512 |
| Its solve rate | 40.44% | 39.63% | 39.72% | 39.63% |
| CPU vs that cap | −5.06% | −6.43% | −2.79% | −6.19% |
| Elapsed vs that cap | −5.64% | −10.40% | −3.34% | −10.10% |

* On changed goals, 480 fixed calls achieved
  39.22%. Inverse cost tied with 0.005% more
  CPU and 7.32% less elapsed. The square root
  rule lost 0.04 points with 0.26% more CPU
  and 7.01% less elapsed. A small difference
  on one clock can move the first cap covering
  both. Here the matched mixtures use only
  384 and 448 because elapsed is limiting.
  The primary advantage against them is mostly
  about elapsed. It offers little evidence
  of a better use of primitive work.
* On original goals the square root rule gained
  0.30 points [−0.11, 0.71] over 480. Its CPU
  ranged from 2.79% less to 1.79% more. Covering
  every order requires 512, which solved 40.07%.
  Every other first covering cap stayed the
  same under this requirement. Against 512 the
  primary rule's elapsed differences ranged
  from −8.37% to +0.47% on original goals,
  −15.16% to −5.97% on changed goals.
* The inverse rule's advantage over the mixture
  ranged from −0.83 to +0.39 points across
  orders on original goals and +0.26 to +0.84
  on changed goals. The square root rule
  ranged from +0.13 to +1.07 and +0.39 to
  +0.55. Intervals group by input root and
  hold the measured prices and learning paths
  fixed. The streams share roots. Medians
  need not come from the same order. During
  part of the measurements a low-priority
  synthetic run used a separate core.
* At the unaltered 1,024 limit the monitor
  reproduced paths, attempts and learning
  updates on both reference streams. The
  live runs passed independent replay of
  returned answers, threshold calculations
  and all policy updates. No traced dev or
  locked test.

[Figure](../reports/learning-value-20261221/live-typed-cost.png).
See `launch/d28cfgrid.py`, `launch/d28cflive.py`,
`launch/d28cfcheck.py`, `launch/d28cfscore.py`,
`d28cf-bills.json`, `d28cf-results.json`
and `d28cf.log`. 2026-12-29 Pacific.
