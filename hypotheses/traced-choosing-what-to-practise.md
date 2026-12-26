# Which training problems are worth another try?

## Before splitting discovery from repair, 2026-12-25 Pacific

**A solver signals its own readiness when it can produce
a plausible but wrong answer.** The cost of correcting
that answer buys both a solution and a test that separates
two programs. Long searches with no plausible solution can
still teach rare skills. A system that always stops at
the first sign of difficulty may never acquire them.
Can we tell when extra effort is likely to teach something
reusable?

[Teacher-student curriculum learning](https://arxiv.org/abs/1707.00183)
tracks changes in performance to allocate practice.
[Enhanced POET](https://proceedings.mlr.press/v119/wang20l.html)
uses transfer among learners and environments. The
[earlier ordering experiment](traced-self-paced-search.md)
chose when to attempt a problem. The [stopping policy](traced-compute-allocation.md)
tried to predict when to stop at deployment. Here the
question is **how to spend a training budget when the
learner can see its own mistakes**. A useful outcome is
a faster learner with the same deployment solver.

* Start with [forward training with corrections](traced-learning-from-corrections.md)
  and no new search. Forward enumeration is independent
  of the limit until the search stops. Replay the decision
  to continue at 2k, 5k, 10k and 20k attempts, inside the
  existing 50k limit. Separate a first submission by the
  cutoff from a first one after it. For a fixed price
  model and vocabulary, the final training label can
  be kept if the whole teaching sequence ended before
  the cutoff. Compare allocating the remaining trials
  only to guesses seen by the cutoff, only to questions
  with no such guess or to every question. Measure
  recovered correct labels per extra attempt and the
  share of long programs retained. A late proposal
  that exhausts a shortened budget can be graded even
  if there is no time to challenge it. Only the final
  verified program qualifies. Check native prefix
  agreement in a live run before relying on this.
* For a change keeping at least 95% of verified labels
  or 90% of the long ones at 20% fewer attempts, implement
  the rule inside the learner. Count all training and
  deployment work. Include uniform caps matched to
  total attempts or the next higher cost, and the full
  learner. Compare against the opposite choice at the
  same initial limit. Match the available feedback and
  keep the original 50k limit per request. Use order
  zero for screening, then the original remaining
  orders for a candidate that comes within a point at
  both 10k and 50k on tune with 10% savings in either
  clock, or gains one point at a cap, improves 4+ there
  and loses at most half a point on the other cap.
* If mistakes alone are a poor signal, try predicting
  the value of a later answer from earlier batches.
  Candidate targets are recovery, action information
  or evidence that a reusable function exists outside
  the original source. Compare predicting each against
  a fixed rule and shuffled rewards. Use no grade of
  the **current** request before attempting it.
* For an improvement require at least 10% less total
  CPU and elapsed without lost solves, or a paired
  increase in solves at 95% over source groups with
  positive change on 4+ after covering both costs.
  Check on the excluded training folds with freshly
  learned functions. Give cheaper comparisons 25%,
  50%, 100% more deployment attempts, doubling further
  to cover both clocks. A diagnostic using fixed
  histories cannot establish the effect on subsequent
  learning. Use no tune, dev or locked test for fitting.

Pilot and evidence under `checkpoints/learning-value-20261221/`
in the main checkout.

## Extra effort after a first guess, 2026-12-25 Pacific

**A guess in the first 20k marks a useful place to keep
working.** In the existing forward-only search logs, this
rule retains 95.55% of the verified labels, including
92.42% of the labels on longer tasks, with 56.46% of
the original attempts. At the 20k boundary, continuing
on these mistakes accounts for 27.74% of the remaining
successes at 18.49% of the remaining work. Most later
successes still come from continuing a search that
produced no program by the cutoff.

| Initial cap | Then practise | Attempts used | Verified labels kept | Labels at 4+ kept |
|---|---|---:|---:|---:|
| 2k | Early guess | 15.65% | 75.07% | 62.01% |
| 5k | Early guess | 25.26% | 84.54% | 73.97% |
| 10k | Early guess | 37.41% | 90.82% | 83.93% |
| 20k | Stop | 46.58% | 93.84% | 88.68% |
| 20k | Early guess | 56.46% | 95.55% | 92.42% |
| 20k | No early guess | 90.12% | 98.29% | 96.26% |

These percentages are relative to full 50k forward
training with a 72.17% verified yield overall and
51.26% at 4+, pooled over orders. Compare with
`rb0-fwd`, `rd1-fwd`, `rd2-fwd` and their separate
initial submission replays. See `launch/cpdiagnose.py`
and `cp-first.json`. This calculation has **no**
estimate of training speed or transfer.

### Before running live

At order zero, use the first 20k only to find a
candidate, then let the challenger spend the rest
of the original 50k. Reverse the choice for the
opposite control. If a first submission appears
before 20k, this control can challenge it within
the 20k total. Otherwise it keeps going to 50k.
Include the unmodified learner at 20k, 25k, 30k
and 50k. Also randomly allocate the 50k cap with
probability 0.185 and 20k otherwise, by a seeded
hash of the question. This matches the estimated
fraction of the additional work spent by the
proposed rule. Use the next uniform cap covering
the live attempt cost, and compare all clocks.
Hold the other settings of the forward learner
fixed, and deploy with discovered backward rules.
Check initial prefix predictions against the full
run while the policies are still identical. Keep
the accuracy and cost rules above.

## Live allocation with a changing library, 2026-12-25 Pacific

**Repeat both the selective and uniform shorter
schedules.** At order zero, the rule that keeps trying
after an early guess meets the initial screen. It saves
17.77% total CPU and 8.79% elapsed at 50k. The simpler
30k budget also qualifies, and did better at 4+ in this
order. Even though the rule retains a greater fraction
of verified long programs than 25k, it does not score
higher on long requests at 50k. The first uniform
budget covering the selective rule's actual attempts
is 30k. The 25k budget comes very close.

| Training | Attempts vs full | Verified | 4+ verified | Tune 10k | 4+ | Tune 50k | 4+ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20k | 48.04% | 67.12% | 43.82% | 67.35% | 51.33% | 72.51% | 61.95% |
| 25k | 57.93% | 68.00% | 45.08% | 68.38% | 53.10% | 73.54% | 65.49% |
| Early guess | 58.04% | 68.92% | 46.07% | 69.07% | 53.98% | 74.23% | 65.49% |
| Random | 58.43% | 67.85% | 45.22% | 68.73% | 53.98% | 72.85% | 63.72% |
| 30k | 66.89% | 69.75% | 48.60% | 69.42% | 55.75% | 74.23% | 66.37% |
| No early guess | 91.86% | 70.87% | 49.44% | 69.76% | 56.64% | 73.20% | 64.60% |
| 50k | 100.00% | 72.82% | 51.97% | 69.76% | 56.64% | 74.23% | 66.37% |

The first submission and final label agree with the
appropriate shorter or longer controls in every
comparable prefix before the policies diverge. The
50k control reproduces the earlier forward run.
Deployment always uses the learned backward rules.
Rotate all choices across the other orders. Retain
the same criteria and keep both uniform controls
around the measured attempt cost.

See `launch/{practise-cp.sh,cpbudget.py,cpstat.py}`,
`cp-early.json`, `cp0*.monotonic.json`
and `audit-cp0*.json`.

## Changing the order removes the apparent tie with full practice

At 50k, pursuing wrong early answers reaches **73.42%**,
the same mean as uniform 25k training with similar work.
The paired difference is 0.00 points [−1.00, 1.01].
Against full practice the change is −0.46 [−1.54, 0.57]
and against random it is +0.57 [−0.24, 1.44].
At 10k the advantage over a uniform 25k is +0.69
[−0.33, 1.75]. These are 95% intervals over source
groups with all orders kept together.

| Training rule | Attempts vs full | Tune 10k | 4+ | Tune 50k | 4+ | CPU at 50k | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20k | 47.64% | 68.04% | 51.92% | 72.74% | 62.54% | −23.18% | −13.50% |
| 25k | 57.34% | 68.38% | 51.92% | 73.42% | 64.01% | −17.73% | −8.91% |
| Early guess | 57.18% | 69.07% | 53.69% | 73.42% | 63.72% | −17.14% | −9.06% |
| Random | 57.87% | 68.27% | 52.21% | 72.85% | 63.13% | −18.62% | −11.24% |
| 30k | 66.13% | 68.61% | 53.69% | 73.77% | 65.49% | −12.08% | −5.89% |
| No early guess | 91.06% | 69.42% | 54.57% | 73.88% | 65.19% | −0.86% | +0.75% |
| Full 50k | 100.00% | 69.53% | 54.87% | 73.88% | 65.19% | base | base |

All comparable prefix checks agreed before the learners
diverged. All first and final submissions were regraded.
See `launch/{practise-cp-repeat.sh,cpstat.py}`,
`cp-all.json` and `audit-cp*.json`.

### What if we reinvest the savings?

No cheaper learner meets the savings criterion with
unchanged solves. Reinvest savings for the shorter uniform
rules, the selective rule and random selection. Freeze each
order's final policy. Give each 25%, 50%, 100% more deployment
attempts, doubling further to first cover full practice on
both measured clocks at 50k, then 10k. Keep medians of
paired job sums, including all training and rule discovery.
Report both the first covering point and the last point at
which *both* costs remain no larger, when available.

A gain only after spending more on either clock does not
demonstrate improvement at fixed compute. Require the
paired positive lower bound and better 4+ at an affordable
point to nominate a new test. If cheaper training buys a
gain but the selective policy fails to beat the best uniform
training cap at those costs, keep the simple cap. A positive
selection result still needs confirmation on freshly learned
folds. No changes to dev.

## Paying for deeper search on new requests, 2026-12-25 Pacific

![Shrinking practice to buy more search](../reports/learning-value-20261221/shorter-practice.png)

**Use the simple cap for this comparison.** At the last
affordable point, practising on all requests at 25k then
allowing 200k on new ones reaches 75.37% vs 73.88% for
50k throughout. The difference on tune is +1.49 points
[0.23, 2.85] with +3.24 on 4+, 7.94% less CPU and 3.53%
less elapsed. Reserving the longer training searches for
requests with early guesses has no clear advantage.
At a 10k deployment reference the largest gains come
from moving more compute to deployment, even at random.

| Reference | Training | Affordable | Solve | 4+ | CPU | Elapsed | First covering | Solve there |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 50k | Uniform 20k | 200k | 74.80% | 67.55% | −11.91% | −6.92% | 800k | 75.03% |
| 50k | Uniform 25k | 200k | 75.37% | 68.44% | −7.94% | −3.53% | 400k | 75.26% |
| 50k | Uniform 30k | 200k | 74.91% | 68.14% | −1.79% | −0.24% | 400k | 75.37% |
| 50k | Early guess | 200k | 75.26% | 67.85% | −5.97% | −3.57% | 400k | 75.72% |
| 50k | Random | 200k | 74.91% | 67.85% | −7.27% | −4.91% | 400k | 75.14% |
| 10k | Uniform 20k | 320k | 75.03% | 68.14% | −1.54% | −0.11% | 640k | 75.14% |
| 10k | Uniform 25k | 160k | 74.91% | 67.26% | −6.25% | −2.91% | 320k | 75.26% |
| 10k | Uniform 30k | 80k | 74.57% | 67.55% | −5.76% | −2.50% | 160k | 74.68% |
| 10k | Early guess | 160k | 75.03% | 67.26% | −4.70% | −3.02% | 320k | 75.37% |
| 10k | Random | 160k | 74.68% | 67.26% | −6.30% | −4.30% | 320k | 75.14% |

Both references train at 50k. The 10k reference gives
69.53% overall and 54.87% at 4+. Its 25k training
alternative gains 5.38 points [3.15, 7.80] overall.
At this budget the simple 20k cap ties the early-guess
rule but leaves just 0.11% elapsed margin. Keeping the
25k cap carries over better when we require both budgets
in each order and treat grouping as shared. All costs
include training and deployment unless explicitly removed.
Intervals are paired 95% over generating programs.

[Practising on half the questions](traced-choosing-questions.md#spending-the-short-search-budget-2026-12-25-pacific)
instead gives the information × yield policy +0.69 points
[−0.88, 2.27] vs 25k at the 50k reference and +1.03
[−0.56, 2.75] at the 10k reference. Include 25k as
a control in the excluded-source test. Keep the decision
on dev open pending those results.

See `launch/{pay-practice-cs.sh,tuneprice.py,practicecontrast.py,group_qs.py,plot-shorter-practice.py}`,
`cs-tune.json`, `qs-cs-{compare,group}.json`,
`cs?k*.monotonic.json` and `audit-cs?k*.json`.

## Before choosing which mistakes to revisit, 2026-12-25 Pacific

The [strongest deployed learner](traced-counterexample-teacher.md#training-from-scratch-with-and-without-duplicated-work)
already skips solved requests. Almost half its training
compute goes to trying the remaining ones again after
learning actions. Can a general sign of progress tell us
which problems benefit from that new ability? The decision
is between passes. The previous test stopped *within* an
initial forward search.

* Use only the mining side. At the end of the second pass,
  try the full correction stage on requests where either
  earlier attempt fitted the visible examples. Also check
  a fit on the most recent pass, a newly obtained fit,
  a changed fit and no earlier fit. Predict that a newly
  obtained or changed fit has higher yield per attempt.
  A stable wrong answer may be particularly amenable to
  correction. Compare with equal fractions chosen by a
  seeded shuffle. Use the independent search traces
  `md-{first,second,third}` to measure opportunity before
  rerunning any search. Count first, second and third
  successes only once and report both marginal and total
  retention including 4+. No assumptions about the effect
  of training from fewer examples at this stage.
* If either-fit retains at least 90% of **new** labels at
  80% or less of third-stage work, prioritize selective
  training. Otherwise take the more efficient of either-fit
  and most-recent-fit for diagnosis and prioritize uniform
  shortening. Fit again from the original first two logs
  plus the chosen subset of the third, random with the
  same size, the whole third pass or no third pass. Also
  run the full third pass with 25k and 50k caps. Keep the
  library and original inference settings fixed in method,
  allowing the learned parameters to vary.
* Compare 10k and 50k tune with a fresh full student, then
  1M for contenders within a point at 50k. A useful saving
  retains performance within half a point overall and one
  point at 4+ at an unchanged deployment cap while reducing
  total CPU and elapsed by 10%. Confirm by a live timed
  run of all changed phases, paying for selection, refit
  and deployment, then compare when reinvesting savings
  at the last affordable setting and first covering setting
  as above. Prefer a simpler uniform cap if selection
  has no measurable advantage. Require fresh excluded
  groups before proposing dev. No dev or locked test.

Evidence under `checkpoints/learning-value-20261221/`.

## Which earlier answers predict useful retries?

The system gets the most from trying again where it made
the same mistake twice. Repeating a wrong answer on both
passes predicts 36.49% of new verified solutions at 14.56%
of the last pass's attempts. Newly obtained wrong fits are
less promising than expected. **Skipping problems without
a plausible answer would lose 52.41% of the new long
solutions.** This misses the selective training target.

| Earlier visible fits | Attempts used | New labels kept | New 4+ kept | Total labels kept |
|---|---:|---:|---:|---:|
| Either | 31.33% | 56.61% | 47.59% | 91.42% |
| Equal share at random | 44.45% | 43.68% | 40.64% | 88.86% |
| Most recent | 31.06% | 55.75% | 46.52% | 91.25% |
| Newly obtained | 10.18% | 8.62% | 8.56% | 81.93% |
| Changed | 6.32% | 10.63% | 10.16% | 82.33% |
| Unchanged | 14.56% | 36.49% | 27.81% | 87.44% |
| Neither | 68.67% | 43.39% | 52.41% | 88.81% |
| Skip last pass | 0.00% | 0.00% | 0.00% | 80.23% |

This replays `md` after checking the earlier independent
grades and digests. Training coverage grows from 68.78%
to 85.73% over the full third pass. Use either-fit for
the diagnostic refit. See `launch/revdiag.py`,
`audit-md-mine.json` and `rev-first.json`.

## Shorter final searches preserve transfer on tune

**Halving the final correction budget is more promising
than deciding which mistakes deserve a retry.** At an
unchanged 50k deployment cap, the 50k and 25k third
passes are within half a point of the full 100k pass.
Both improve on returning only to problems where we
had made a plausible guess. These frozen scores use
the original learned library and handwritten joins,
with the third pass changing the prices of its actions.

| Final practice | Verified training | 4+ | Tune 10k | Tune 50k | 4+ at 50k |
|---|---:|---:|---:|---:|---:|
| Skip | 68.78% | 46.63% | 68.38% | 71.48% | 61.06% |
| Earlier plausible fit | 78.37% | 59.13% | 70.79% | 72.85% | 62.83% |
| Same share at random | 76.18% | 57.30% | 70.10% | 73.20% | 64.60% |
| 25k | 83.05% | 68.68% | 71.13% | 73.54% | 64.60% |
| 50k | 84.56% | 71.07% | 71.48% | 74.23% | 65.49% |
| 100k | 85.73% | 72.89% | 71.48% | 73.88% | 64.60% |

At 50k, the pilot estimate including deployment saves
20.89% CPU and 17.85% elapsed by halving the third cap,
or 28.47% and 23.02% by quartering it. **The full-cap
mining search was timed earlier.** All phases were
charged once including a fresh refit of each final
learner. The selective refits use existing paths and
supply no time estimate. The fresh full fit reproduces
the previous model. Independent audits agree on grades.
See `launch/{revisit-rev.sh,revslice.py,revcheck.py}`,
`rev-price.json`, `rev{10,50}-proof.json` and
`audit-rev{10,50,-mine}.json`.

### Before repeating all changed stages

Repeat 25k, 50k and 100k from the identical second-pass
policy including a fresh timed third pass, final fit and
10k, 50k and 1M tune deployments. Check exact trace and
model parity against the pilot. Include the random refit
in the 1M solve check too. The primary comparison is
50k practice vs 100k, first at 50k deployment. Compare
1M as the long-horizon check. For each uniform survivor,
increase deployment as above to the first cap paying for
the full teacher on both clocks and report the last
affordable point. Include a 10% increase in the grid at
1M since training matters less there. No benefit from
selection is assumed. Require a positive lower paired
95% bound and improvement on 4+ at an affordable point
on excluded groups before proposing a solve gain on dev.
A cost-only follow-up may instead test retaining accuracy
within half a point and gaining at least 10% on both
clocks.

## Full cost after shortening the last pass, 2026-12-26 Pacific

[Accuracy when the student spends its training savings](../reports/learning-value-20261221/final-practice.png)

**The unchanged 50k deployment is cheaper with either cut.
Reinvesting the savings raises solve rate on tune.** The
first two passes are identical. They teach prices, then
new functions. The final pass tries to solve the remaining
training problems with those tools and corrects rejected
fits. Here only its attempt cap changes. The new policies
pay for their own training searches, verification, fits
and deployment. The shared earlier work is charged to
each policy. Repeated all changed stages.

| Last practice | Search | Solve | 4+ | CPU change | Elapsed change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100k | 50k | 73.88% | 64.60% | — | — |
| 50k | 50k | 74.23% | 65.49% | −17.46% | −11.79% |
| 25k | 50k | 73.54% | 64.60% | −25.69% | −17.59% |
| 50k | 400k | 75.95% | 69.91% | −8.88% | −5.25% |
| 25k | 800k | 76.63% | 72.57% | −9.23% | −5.43% |
| 100k | 1M | 77.32% | 72.57% | — | — |
| 50k | 1M | 76.98% | 71.68% | −14.72% | −10.36% |
| 25k | 1M | 76.98% | 72.57% | −22.35% | −16.28% |
| 50k | 1.5M | 76.98% | 71.68% | −7.30% | −4.36% |
| 25k | 2M | 77.66% | 74.34% | −8.76% | −3.82% |

With the 50k reference, the last affordable gains are
+2.06 points [0.68, 3.78] from 50k practice and +2.75
[0.69, 5.14] from 25k. The 50k practice learner scored
76.98% with 800k deployment but went 0.14% over on elapsed
time. The first cap exceeding both costs was 1.6M,
giving 76.98% for each practice cut.

The gains shrink at 1M. Both learners save over 10% on
each clock with the same attempt cap and fall 0.34 points
on tune. For 25k practice the change at the last affordable
cap is +0.34 [−0.73, 1.56]. The first points covering
both clocks give 76.63% at 2M for 50k practice and 77.66%
at 4M for 25k practice. The random subset refit scored
76.63% at 1M, with no measured training cost for selection.

At 10k the original 71.48% becomes 71.48% or 71.13%
with 50k or 25k practice. Both cuts can fund 640k, giving
76.63% (+5.15 [2.76, 7.88]) and 76.29% (+4.81 [2.26, 7.59])
with 71.68% on 4+ in both cases. The first uses just
0.03% less elapsed time than the reference. The preceding
320k point still gives 75.60% with 6.81% less CPU and 3.42%
less elapsed. Both first cover at 1.28M with 76.98%.

Treat all these as screening comparisons. The sharp drop
in gains as the deployment budget increases matters for
transfer. A gain from saving training time on tune can
shrink on a larger set of requests. Noninferiority has
not been established by these intervals.

The first validation stopped on an older config missing
the optional inverse file field. It used the same default
handwritten joins. Made that default explicit in the check
and reused the completed 50k mining cell. The new searches
reproduced the earlier paths, attempts, executions and grades
exactly. Model arrays agreed within numerical tolerance and
the vocabularies matched. See `launch/{practice-depth-rvtx.sh,revisit_pay.py,revcheck.py,tuneprice.py,plot-final-practice.py}`,
`practice-depth-{rvt,rvtx}.log`, `rvt{50,1000,10}-read.json`
and `audit-rvt*.json` in the same campaign folder.

### Before repeating the full schedule on excluded groups

Fit again from scratch inside each training fold. Include
the original 100k last pass, 50k as primary and 25k as
the cheaper variant. Predict a 10% total saving on CPU
and elapsed at 50k deployment with at most half a point
lost overall and one at 4+. Check 1M, then 10k. Use fresh
timings and grades. Rotate the order of the alternatives
by fold. This learner is deterministic, so start with
one fit per fold, counting each distinct shared prefix
in every learner's cost. Sum over folds. Repeat timing if
a claim turns on a difference of less than 3% between
cost and budget on either clock. Count the median of three
measurements in that case. Report sensitivity separately.
Keep the same attempt grid, source intervals and criteria
for a gain from reinvesting as above.

Share the full and half schedules with the
[comparison of earlier passes](traced-counterexample-teacher.md#does-the-order-of-learning-matter-at-a-fixed-practice-budget)
if the schedule tests qualify on tune. Within each learner use the same trained policy,
library and attempt budget across deployment timing repeats.
No selection on dev or access to the locked test.

## Shortening the last pass on excluded groups

At the original 50k limit, halving the final search
saves 14.83% CPU and 10.42% elapsed. Accuracy is 75.55%
vs 75.69% overall, 60.53% vs 60.96% on 4+. Cutting it to
25k saves 23.16% and 15.76%, but loses 0.54 points
overall and misses the accuracy margin. At 200k deployment
the shorter schedules reach 76.86% and 76.62%, giving
+1.17 points [0.58, 1.79] and +0.93 [0.29, 1.57],
respectively, over the original at 50k. The first result
hinges on a close clock and [changes on repeat](#the-timing-repeat-changes-the-affordable-cap).
See the [common comparison and
timing plan](traced-counterexample-teacher.md#one-pass-and-a-larger-deployment-on-excluded-sources).
The single 100k pass merits a closer look.

At a 10k deployment reference, cutting the last practice
pass in half or to a quarter gives 71.75% against 71.94%
before spending the savings. Increasing search to 80k
or 160k respectively yields 76.04% or 76.28% at lower
cost. The 160k half-length arm exceeds the elapsed budget
by only 0.29%. At a 1M reference neither reduction buys
a clear solve gain. See the [horizon comparison and timing
checks](traced-counterexample-teacher.md#how-long-do-the-training-savings-help).

## The timing repeat changes the affordable cap

**The half-length last pass can pay for 100k at the
50k reference.** At 200k the median uses 0.45% less
CPU and 0.77% more elapsed than the original. The
largest affordable step on this grid gives 76.23%
vs 75.69%, +0.54 points [0.10, 1.00] and +0.84 at
4+, saving 9.97% CPU and 8.90% elapsed. At equal
attempts it saves 14.54% CPU and 9.26% elapsed, missing
the requirement of 10% on both clocks. The quarter-length
pass still buys 200k. Neither exceeds the results of
[single-pass practice](traced-counterexample-teacher.md#repeated-timings-confirm-the-single-pass-at-50k).
See `sfr50-read.json` in the same evidence directory.

## Repeated costs on the other budgets

The 10k reference still buys 80k with half the last
practice pass and 160k with a quarter. At 160k the
former now exceeds elapsed by 2.07% and CPU by 1.58%.
At the 1M reference the half-length pass can afford
1.1M after repeats, 77.84% vs 77.93%. A further
measurement at 1.25M exceeds both clocks. The quarter
can afford 1.25M at 77.69%. See `sfr{10,1000}-read.json`
and [the comparison to a single practice pass](traced-counterexample-teacher.md#repeats-at-the-two-ends-of-the-budget-range).
