# Can a learner get better practice by rejecting a wrong answer in place?

## Before continuing forward search through a rejected solution

A learner has an advantage over its deployed solver.
It can find out that its answer was wrong. The usual
one-pass practice discards it. [Early joins](traced-feedback-and-discovery.md#counterexamples-improve-retries-without-improving-transfer)
tried another search after a speculative answer, mostly
with a new example. [Alternative final answers](traced-behavioural-evidence.md)
were hard to select without feedback later. Can we
afford to make the decision **during practice**, while
the search that produced the candidate is still live?

* Use ordinary untrained 100k practice on mining training
  requests. Preserve every displayed example, value
  equivalence and price. At a proposed forward answer,
  including a direct input read, ask the [selective
  verifier](traced-selective-verification.md) whether to
  stop. Accept a verified candidate immediately. Otherwise
  retain the in-progress search, including the chart and
  cache. Other proposals can still hit the goal even though
  its first representative stays in the chart. Rejected
  proposals count. Do not open a new join phase after a
  rejection. Leave the terminal join unchanged when
  forward search finds nothing. Never exceed the original
  limit. No use of verification feedback to construct
  features or to solve evaluation questions.
* Allow up to 4,096 more proposals after a rejection or
  32 shown fits including the first, matching the
  [alternative answer screen](traced-behavioural-evidence.md#upper-bound).
  Also try 512 extra and 8 fits, or 32k extra and 32
  fits. If none verifies, retain a failed example for
  accounting only. Reproduce the reference before each
  continuation. Independently replay the submitted
  programs, first answers and reported corrections.
  Include the cost of all checks, even undelivered ones.
* Refit using just verified solutions with 96 inventions,
  PCG, and the original visible questions. Compare
  practice coverage, attempts, CPU and elapsed, and
  solve rate at 10k and 100k on training tune. Include
  ordinary verification with no continuation and a
  run with the new code stopping after its first answer.
  Expect most useful repairs early because later
  equivalent answers often fail on the same example.
  Test how often a previous counterexample already
  refutes the next candidate.
* Pursue further cost reduction if practice improves
  by a point and at least half the rejections could be
  checked on one known mistake. For a transfer study
  require at least half a point mean gain across the two
  deployment caps, no 4+ loss on average and at most
  5% extra CPU and elapsed on 100k practice plus fit,
  or a point mean gain within 10% extra on both clocks.
  Compare the cheaper policy at extended budgets if
  it survives. No dev or locked test. Main checkout
  `checkpoints/learning-value-20261221/`, prefix
  `d28dv`. 2026-12-29 Pacific.

## Continuing through an error solves more practice problems

![Revising an answer during untrained search](../reports/learning-value-20261221/revising-practice.png)

**More training solutions did not yield a better policy.**
The primary method recovered 22.10% of initially wrong
forward answers within their original search budgets.
Practice rose to 72.77% from 69.80%. Only 0.44 points
of the 2.97-point gain came from questions of length 4+.
After refitting on all verified solutions, solve rates
on tune fell at both limits. No transfer run or dev use.

| Further proposals allowed | Practice | Δ attempts | Δ training CPU | Δ training elapsed | Tune 10k | Tune 100k | Wrong at 100k |
|---|---:|---:|---:|---:|---:|---:|---:|
| None, selective verification | 69.80% | — | — | — | 71.82% | 74.91% | 17.87% |
| 512 | 71.65% | +0.19% | +3.41% | +3.46% | 71.48% | 74.91% | 18.21% |
| 4,096 | 72.77% | +1.37% | +2.46% | +2.75% | 70.79% | 74.57% | 18.21% |
| 32k | 74.09% | +8.72% | +8.05% | +7.47% | 71.48% | 75.26% | 17.87% |

* Training costs include the fit. Single timings, including
  checks of every candidate. Turning off continuation in the
  revised solver cost 0.42% more CPU and 0.34% more elapsed.
  Ordinary full Python grading instead of selective verification
  cost 31.48% and 24.56% more. Both reproduced the baseline
  weights, programs and work. All original first proposals and
  independently replayed grades match. No verification labels
  entered deployment.
* **94.87%** of the later wrong candidates in the primary
  comparison fail on the first example that had disproved
  the original answer. This includes evaluation failures.
  At the shorter and longer limits the shares were 93.62%
  and 94.53%. The opportunity is to reuse that single piece
  of feedback when verifying later candidates.
* A source check matched a longer identifier and stopped
  before timing. Narrowed it. The first audit treated the
  union of the disjoint practice and tune requests as required
  of every run. Audited the populations separately on the same
  timed runs. See `d28dv-results.json`, `d28dv.log`,
  `d28dvfix.log`, `d28dvsplit.log`, `audit-d28dv-mine.json`,
  `audit-d28dv-tune.json`, `launch/d28dvdriver.py`,
  `launch/d28dvlive.py`, `launch/d28dvcell.sh` and
  `launch/d28dvsplit.py`. 2026-12-29 Pacific.

## Before returning evidence with a rejection

A student that can execute programs can reuse a
**specific failure**. It can check the next proposal
against that failure before asking a more expensive
teacher. How many teacher calls can it save? Does that
help when the verifier is cheap? Here verification
returns either a bit or a bit plus one labeled pair.
This separates the cost of the interaction from the
length of a search. The pair reveals more information.

* Replay the recorded sequence of practice proposals for
  the 4,096 continuation, with short and long as robustness
  checks. No further synthesis is needed to identify
  the outcome at a teacher call limit. The order of
  enumeration and all decisions up to stopping are
  independent of such a limit. A candidate passing the
  displayed examples may ask the teacher once for a
  verdict. Stop immediately on a verified answer or on
  reaching the interaction allowance after a rejection.
  Include original submissions and terminal joins in both
  downstream totals. No review for a search with no answer.
* Compare a verdict alone to remembering the first failing
  example, the latest failure returned by the oracle, or
  all returned failures on this problem. A control receives
  one random held-back training pair after a rejection
  (seed zero, without replacement until exhausted). Also
  give it memory for all reveals. The learner can check
  any returned example on its own. Keep a previous witness
  only within its question. No access to hidden tests
  on deployment. Check unlimited feedback and caps of one,
  two, three, four and eight queries per question. Report
  verified practice solves overall, fraction of all possible
  **corrections** retained, and reduction in paid verdicts.
* Require at least 90% of recoverable corrections using only
  two queries per question, at least ten points above both
  blind and random feedback on those corrections, or a
  reduction of 35% in verdicts with all original corrections
  retained, at least ten points better than random feedback.
  Pair by generating source. Allow the primary comparison
  of remembering all failures to qualify on either test.
  Before claiming any CPU benefit, time the complete loop
  with both a native verifier and the ordinary Python grader,
  including witness construction and student executions.
  No dev or test. Prefix `d28dw`. 2026-12-29 Pacific.

## Most corrections fit in two calls if the teacher explains an error

![Recovery of corrections under a limit on teacher calls](../reports/learning-value-20261221/two-teacher-calls.png)

**With at most two teacher calls per practice question,
a counterexample retained 93.44% of the possible
corrections.** A verdict retained 55.74%. Giving a random
labeled example on rejection retained 77.05%. In the
primary comparison the advantage over a random reveal
was 16.39 points [5.66, 27.94]. The share of *all*
practice questions solved was respectively 72.58%,
71.46% and 72.09%, versus 72.77% with unlimited feedback.

| Maximum continuation | Verdict alone | Random pair | Failed pair | With all corrections, reduction in calls from random pairs | From failed pairs |
|---|---:|---:|---:|---:|---:|
| 512 | 65.79% | 86.84% | 97.37% | 9.22% | 10.66% |
| 4,096 | 55.74% | 77.05% | 93.44% | 30.29% | 33.81% |
| 32k | 51.14% | 73.86% | 92.05% | 43.29% | 47.44% |

The first three columns measure recovery of available
corrections with two calls. With this limit there is
only one earlier rejection to remember. With three calls
the corresponding primary recovery rates were 75.41%,
96.72% and 98.36%. The last two columns allow enough
calls to recover everything and remember all replies.
With unlimited calls in the primary comparison,
remembering only the first mistake reduced interactions
by 32.94%. Remembering only the latest saved 33.36%.
Most of the savings in calls with unlimited feedback
also occur with a random reveal.

Checked that shorter records are prefixes of the longer
ones and re-executed alternatives on additional practice
inputs. Paired 95% intervals resample generating programs,
keeping the seed-zero ordering of random reveals fixed.
The teacher has more information than the student. Only
the specific pair it returns is available for independent
checking. This is replay. A saved teacher call can still
cost CPU. No inference on new questions or evaluation
feedback. See `launch/d28dwgrid.py`, `d28dw-results.json`
and `d28dw.log`. 2026-12-29 Pacific.

## Before charging for the student's own checks

Try the replay rule while the search is running.
The teacher spends its own compute to grade the whole
candidate, including the shown pairs. The student can
spend some of its own to avoid calling the teacher.
Do those costs add up to less than simply asking?

* Use the 4,096 continuation in original practice.
  Compare verdicts alone, random reveals and returning
  the earliest failure. The latter two remember all
  replies in the question. Use the frozen random draw.
  Time unlimited feedback, up to the same 32 proposals.
  Also time the limit of two calls for verdicts and
  counterexamples. Stop on using the last call.
  Compare attempts, programs, calls, costs and coverage
  to the original replay on identical questions.
  Audit against ordinary Python grading independently.
* Give the teacher either the full Python grader or
  selective verification with its Python fallback.
  Include finding the witness. The student checks the
  returned examples with the native probe and falls
  back to Python on an unknown result. Use no cached
  labels across problems or runs. Measure whole practice
  and the time spent in verification, including student
  checks. Use the same search and recorder in each
  condition. Check the unrestricted conditions give the
  same verified lessons. There is no change to the fit
  or deployment in that comparison.
* For the two-call conditions require at least a
  half-point gain in verified practice solves for the
  corresponding teacher at 5% or less extra CPU and
  elapsed. This is about usable supervision. For a
  compute win require at least 5% savings on both
  clocks with unchanged outcomes under unlimited
  supervision. Repeat across rotations for a qualifying
  teacher. Inspect the difference against random
  feedback before attributing savings to a selected
  counterexample. No dev or test. Prefix `d28dx`.
  2026-12-29 Pacific.

## The two-call gain survives live search

![Practice solves and costs including verification](../reports/learning-value-20261221/reusing-a-reply.png)

**A counterexample raised verified practice from 71.46%
to 72.58% with at most two calls per question.** The learner
used 4.40% fewer verdicts and 0.42% more proposals. Both
compared to stopping after two yes-or-no replies. It still
had the 100k limit. No question used more calls than allowed.

| Teacher | Change in check CPU | Whole practice CPU | Whole practice elapsed |
|---|---:|---:|---:|
| Selective verifier, two calls | −0.78% | +0.28% | +0.85% |
| Python, two calls | −4.44% | −1.19% | −1.00% |
| Selective verifier, all calls | −10.42% | +0.13% | +0.38% |
| Python, all calls | −20.07% | −5.39% | −4.81% |

* The two-call rows use medians over orders. With no tighter
  limit than the original continuation, all policies produced
  identical verified lessons at 72.77%. No variant met the
  5% saving on both clocks, so those rows are single timings.
  Random examples already saved 5.52% CPU and 4.88% elapsed
  with the Python verifier in that comparison. The selected
  failure is most useful when answers from the teacher are
  scarce. It does not yield a clear advantage on whole
  practice time.
* Both teachers reproduced the replayed calls, corrections
  and stopping points. Checked verdicts, each rejection
  by a known example, returned evidence on competing
  answers and the final grades. Costs include both
  participants, ending before the fit. No claim about
  solves without feedback. See `d28dx-results.json`,
  `d28dx-plan.json`, `d28dx-orders.json`,
  `audit-d28dx-train.json`, `d28dx.log`,
  `launch/d28dxgrid.py`, `launch/d28dxlive.py`,
  `launch/d28dxcell.sh` and the previous search adapter.
  2026-12-29 Pacific.

## Before saving the second call until after learning

The first answer can teach a reusable failure. So far the
second attempt used the same view of the search. What if
the pupil first learns from its successes elsewhere, then
reconsiders the questions on which it was wrong? It now
has new functions and a new distribution over their use.
An [earlier three-pass study](traced-counterexample-teacher.md#older-tests-catch-frequent-mistakes-but-little-expensive-work)
found that remembering failures would seldom save much
of the search. Here the goal is better examples for the
learner at a given cost.

* Start with the public one-pass 100k learner with
  [selective verification](traced-selective-verification.md)
  and [PCG](traced-fitting-search-prices.md). On a
  rejected answer the teacher can also return the
  first additional pair that disproves it. Record
  the rejection during the run. The learner gets one
  more search of 100k on every remaining request,
  using its new library and prices and the additional
  failed example when available. No new information
  for questions without a submitted answer. Ask for a
  verdict on the second submission. Stop there.
* Keep the library, add the new verified answers for a
  final fit by `--extend`. Use the original displayed
  examples only for fitting and for features at both
  stages. Count every fit, search, stored message and
  grade. Compare to a verdict without a message, a
  random extra training pair after rejection (same
  draw as before), and ordinary repeated counterexample
  feedback on the second pass. The latter is allowed
  more interactions. Include the original policy and
  [three-stage corrected learner](traced-counterexample-teacher.md#what-changes-with-a-long-deployment-budget).
  Give the latter the same selective checks of final
  submissions, PCG and current search options. Preserve
  its 50k and 100k unlifted practice with initial price
  fit and subsequent library, and 100k corrected final
  stage. First compare this faster version to the
  previous fit to catch any decision changes.
* On training tune deploy at 100k and 400k attempts
  with all learned policies, no feedback. Check
  verified practice, how many earlier mistakes are
  corrected, solve rate, 4+, errors and both clocks.
  Verify the exposed examples and grades independently.
  Advance the two-call learner if it uses 10% less of
  both clocks than three stages at 400k with no more
  than half a point lost on average or if it adds
  half a point at no extra cost. Require no mean 4+
  loss above one point either way. Prefer failed
  examples, then no message, then random. Price the
  alternative with repeated feedback separately by
  the same rule. A benefit specific to counterexamples
  needs to beat both controls.
* For survivors, refit inside source complements
  and compare with one pass and the faster corrected
  recipe at the first budgets covering both clocks.
  Register this separately. Without a survivor, measure
  the cost of updating the original three-stage recipe
  if decisions agree or tune solves do not fall on
  average. Keep dev for a frozen comparison. No
  locked test. Prefix `d28dy`. 2026-12-29 Pacific.

## Waiting until after learning clears the tune screen

![Carry a failed example through a refit](../reports/learning-value-20261221/learn-before-retrying.png)

**The learner that kept a counterexample did best on
tune.** At 100k it solved 76.63% and at 400k it solved
77.66%. The faster three-stage recipe reached 75.26% and
75.95%. The two-stage job used 22.05% less CPU and
20.74% less elapsed at 400k. The one-pass solver reached
76.63% at 400k on a substantially smaller bill. Single
timings on a screen. No comparison at matched cost yet.

| Second stage | Earlier mistakes corrected | Earlier misses solved | Practice | Tune 100k | Tune 400k | 4+ at 400k |
|---|---:|---:|---:|---:|---:|---:|
| Verdict only | 23.61% | 41.56% | 79.06% | 75.95% | 76.63% | 70.80% |
| Random extra pair | 41.64% | 41.56% | 82.37% | 75.95% | 77.32% | 71.68% |
| A failed pair | 54.11% | 41.56% | 84.66% | 76.63% | 77.66% | 72.57% |
| Repeated feedback | 62.60% | 44.44% | 86.56% | 75.95% | 76.98% | 71.68% |

The first three retried the remaining requests with the
new policy. Only a mistake could supply a reply from
the first pass. The last allowed more feedback on
the second pass without the earlier reply. It got
the best practice coverage. The first fit is identical
with or without recording the counterexamples.

The faster three-stage practice reproduced the original
programs and grades in every stage. The rounded prices
changed some work. On tune 93.81% of attempt totals matched
at 100k and 93.47% at 400k, with every proposed program
unchanged at both budgets. A difference in priors after
extending the fit was below 2 × 10⁻¹⁵ in absolute
log probability. All exposed training examples and
grades checked. See `d28dy-results.json`, `d28dy.log`,
`launch/d28dygrid.py`, `launch/d28dytrain.py`,
`launch/d28dylive.py` and `launch/d28dycell.sh`.
2026-12-29 Pacific.

## Before testing a learned retry on excluded sources

All the two-stage options cleared the screen against the
three-stage learner. Keep the registered preference for
a saved counterexample. The important competition is
now the **single pass with more deployment search**.
Also check the upgrade to the three-stage policy.

* Refit the same seven recipes on each source complement.
  Compare the primary learner with one pass, faster
  three-stage practice, a retry with just verdicts and
  one with a random reveal. Evaluate repeated feedback
  against one pass and faster three stages too. The
  comparison within the two-call methods uses identical
  first decisions. The primary comparison at 100k and
  the longer check at 400k have no deployment feedback.
  Include all grades, practice, communication and fits.
  The complete comparison uses each complement's own
  deployment. Pair by originating program, also for 4+.
  Check each returned program, exposed failure, task
  exclusion and prior stage ordering.
* Compare total CPU and monotonic elapsed pooled over
  complements. First run the common caps. For each
  candidate and control pair extend the cheaper side
  by 25%, 50%, 100%, 200%, then double total attempts
  as needed to cover both clocks. If initial clocks
  disagree, extend the control. Share measurements
  of identical arms and limits. Freeze crossings before
  comparing grades. Show the matched-limit comparison
  as well, because the price grid can overshoot.
* Prefer the 100k comparison then 400k. To pursue a
  solve win require a positive paired 95% lower bound
  over one pass at covered cost, no mean loss versus
  three stages and no 4+ loss above half a point
  against either. Also pursue saving at least 10% on
  both clocks over three stages at the same limit if
  the change in solves is nonnegative with a lower
  bound above −0.5 points versus both it and one pass
  at covered cost and the same 4+ condition. Allow at
  most half a point more wrong than either reference.
  Require a positive lower bound against both controls
  for attribution to the specific example. Prefer the
  primary learner, then repeated feedback. Do not
  promote alternatives on small differences in
  reused tune scores.
* If a candidate qualifies, repeat the relevant bills
  in rotated orders, using the median on each clock
  and checking every order. Also repeat the faster
  three-stage recipe against the previous one if it
  saves 5% CPU and 10% elapsed at either cap with at
  most 0.25 points lost in solves and 0.5 at 4+.
  Confirm before any dev registration. Keep locked
  test closed. Evidence prefix `d28dz`. 2026-12-29 Pacific.

## A second pass does not beat spending the time on new problems

![Retry with a learned policy against one pass and deeper deployment](../reports/learning-value-20261221/one-pass-or-retry.png)

**Keep one pass.** At 100k on excluded sources,
revisiting mistakes after learning increased solves
from 75.74% to 76.47%. But the one-pass solver could
already afford 300k, reaching 76.91% with lower CPU
and elapsed. At 400k the evidence for a difference
in either direction is weak. Wrong answers were
less frequent with the retry than with a longer
one-pass deployment.

| Retry with a failure | One pass | Change in solves, points | Change at 4+, points | Change in wrong, points |
|---|---|---:|---:|---:|
| 100k | 300k, cheaper | −0.44 [−1.16, 0.29] | −1.12 | −1.27 |
| 100k | 400k, mixed cost | −0.83 [−1.62, −0.05] | −1.83 | −1.12 |
| 100k | 600k, covers both | −0.93 [−1.75, −0.10] | −1.83 | −1.41 |
| 400k | 600k, cheaper | +0.05 [−0.63, 0.73] | −0.42 | −0.49 |
| 400k | 800k, mixed cost | −0.15 [−0.83, 0.54] | −0.98 | −0.63 |
| 400k | 1.2M, covers both | −0.34 [−1.05, 0.35] | −1.69 | −0.58 |

The covering one-pass runs spent 18.90% and 29.88%
more CPU than the respective retries. The mixed
comparisons are sensitivity checks. They used 1.02%
and 4.82% more CPU but 8.19% and 2.73% less elapsed.
Intervals pair by source. The gaps against the
covering runs do not establish a loss at identical
cost. Repeated feedback also fell behind the covering
one-pass runs by 1.22 and 0.68 points respectively.

**Explaining a mistake mainly helps the current
problem.** During practice the retry solved 53.98%
of earlier mistakes, versus 41.25% after a random
extra pair and 23.34% with only a verdict. This raised
verified practice from 69.80% in one pass to 84.56%.
Repeated feedback reached 86.19%. After the extra fit
the counterexample beat a verdict alone at equal
deployment limits, by 0.68 [0.25, 1.14] and 0.63
[0.19, 1.12] points. It trailed the random reply
with more search by 0.05 points at both budgets.
Neither attribution nor the performance test passed.

**The simpler upgrade is worth repeating.** With
selective verification and PCG, three stages reached
the previous 76.38% and 77.25% on exactly the same
questions. Whole-job CPU fell 18.66% and 15.50% and
elapsed fell 34.74% and 30.68% respectively. All are
first timings, including training. Every training
membership, returned answer, saved failure and grade
checked independently. No dev or locked test here.

See `d28dz-frozen.json`, `d28dz-audited.json`,
`d28dz-results.json`, `launch/d28dzgrid.py`,
`launch/d28dzcore.py`, `launch/d28dytrain.py` and
`launch/d28dzread.py`. 2026-12-29 Pacific.

## Before repeating the comparison

Repeat qualifying practice and deployment with two
rotated timing orders, including every intermediate
fit. Include the original timing and take separate
medians of the whole jobs on CPU and elapsed. Compare
each order too. Require exactly the same fitted
weights, submitted answers and attempts between
repetitions of the same job. Check all grades again.
A timing repetition carries no extra statistical
weight. Retain the same source pairing and decision
rules. Use the registered order of preference for
second passes, then repeat the three-stage upgrade
at both caps if it met its threshold at either.
Freeze comparisons by median bills before reading any
new grades. Register a dev comparison only if a
candidate still qualifies with the median costs.
All comparisons use the current search options. The
older 1M reference used indexed search, a separate
comparison. Prefix `d28ea`. 2026-12-29 Pacific.

## The same grades with faster verification and fitting

![Training and whole-job savings after corrections](../reports/learning-value-20261221/faster-corrections.png)

**Use selective verification and PCG if training
in stages.** With an entire deployment charged to
each fit, the change saved 18.30% CPU and 34.65%
elapsed at 100k and 15.36% CPU and 30.54% elapsed
at 400k. The savings passed the screen in every
timing order. Training alone saved 22.10% CPU and
39.43% elapsed. Both changes were applied throughout
practice, including intermediate fits.

| Search limit | Solved by both | 4+ | Wrong | Identical programs | Identical attempt totals |
|---|---:|---:|---:|---:|---:|
| 100k | 76.38% | 62.36% | 17.24% | 100.00% | 91.33% |
| 400k | 77.25% | 63.34% | 18.27% | 100.00% | 90.79% |

All deployment decisions and grades agree across
the two methods. Practice grades also match but in
the final correction stage of split 2 the returned
programs matched on 99.78%. This includes a change
in a verified solution. Treat the agreement in
deployment as empirical. Within each method all
timing repetitions reproduced every fitted array,
decision and work total. The earlier timing is
included. Profiles use a warm build, whole training,
deployment and grading, with independent replay
outside the bill. These are excluded training
sources. No dev or test.

See [how to run the comparison](../docs/GUIDE.md#compare-the-costs-of-complete-training-jobs),
`d28ea-frozen.json`, `d28ea-results.json`,
`launch/d28eagrid.py` and `launch/d28dzcore.py`.
2026-12-29 Pacific.

## Before reinvesting the cost of verification on traced dev

Does making all three stages cheaper change when they
are worth the time? [The short comparison](traced-refining-examples.md#one-pass-still-wins-the-short-job-with-the-same-scheduler)
favored one pass. At a [longer limit](traced-counterexample-teacher.md#what-changes-with-a-long-deployment-budget)
three stages did better but the gain was uncertain.

* Freeze the original and updated three-stage learner
  from the source comparison. Compare them first at
  the same limit to isolate selective verification and
  PCG together. Include current one-pass practice and
  PCG as the cheap alternative. Use the current type
  delays and backward refinement throughout. Use 50k
  for the short reference and 1M with indexed list
  search for the long reference, common to all methods
  within each comparison. Show agreement with archived
  programs as a historical check. Fit on training with
  tune excluded. Check each fitted model against
  training tune's copy, then independent grades,
  exclusion and repeatability. The warm native build
  and separate audits are outside the bill, as before.
* At each reference pay for all training, grading,
  fits and one deployment. Alternate the three recipes
  and use medians of the repeated whole jobs. Extend
  the updated learner until it costs at least as much
  as the original on both clocks. Keep its largest
  cap fitting **both** clocks. If none fits, show
  the same cap and report the overrun. Extend one
  pass until the first cap that covers the chosen
  updated job on both clocks. Also report the largest
  fitting cap in every timing order. Only time
  determines the caps. At the short reference try
  55k, 62.5k, 75k, 87.5k, 100k, 125k, 150k, 200k,
  250k, 300k, 350k, 400k, 500k, 600k, 800k and 1M,
  then double. At 1M try 1.1M, 1.25M, 1.5M, 1.75M,
  2M then double. Share identical jobs.
* I expect the cheaper fit to buy enough extra search
  to improve on the original 50k solver. A gain needs
  a positive paired 95% lower bound by generating
  program and a positive mean at 4+. Keep recommending
  one pass for short jobs unless the new solver also
  beats the first covering one-pass search on both
  criteria. Report wrong answers separately. For 1M
  I expect the same solves as the old learner for at
  least 5% less CPU and 10% less elapsed with at most
  0.25 points lost overall and 0.5 at 4+. Show the
  extra search and the one-pass comparisons as well.
  Keep conclusions about these budgets separate.
  Reused dev, no decisions about search from its
  labels. No locked test. Prefix `d28eb`. 2026-12-29 Pacific.

## What faster training buys on traced dev

![Solve rates at the measured cost of learning and search](../reports/learning-value-20261221/dev-budget-curves.png)

**For one short deployment, keep one pass. For long
searches keep the faster three stages at 1M as a
comparison.** Cheaper training raised the
short three-stage result from **65.00% to 67.33%**
when reinvested. At the longer limit it preserved
**69.50%** and saved **10.01% CPU and 19.67% elapsed**.
Further search there increased mistakes.

### One deployment for each fit

| Training | Search limit | Solved | 4+ steps | Wrong | CPU change | Elapsed change |
|---|---:|---:|---:|---:|---:|---:|
| Old fit | 50k | 65.00% | 39.33% | 17.17% | 0.00% | 0.00% |
| New fit | 50k | 65.00% | 39.33% | 17.17% | −19.34% | −31.08% |
| Spend savings | 200k | 67.33% | 43.33% | 20.67% | −1.40% | −19.66% |
| One pass | 50k | 63.50% | 37.67% | 17.83% | −57.26% | −65.28% |
| One pass within both | 500k | 67.67% | 44.00% | 22.67% | −8.60% | −33.08% |
| One pass covering both | 800k | 68.00% | 44.67% | 23.17% | +24.19% | −10.16% |
| Old fit | 1M | 69.50% | 46.33% | 21.83% | 0.00% | 0.00% |
| New fit | 1M | 69.50% | 46.33% | 21.83% | −10.01% | −19.67% |
| Spend savings | 1.1M | 69.50% | 46.33% | 22.17% | −4.09% | −15.20% |
| One pass | 1M | 68.50% | 45.33% | 23.33% | −31.86% | −42.28% |
| One pass within both | 1.5M | 68.67% | 45.67% | 24.00% | −8.14% | −22.40% |
| One pass covering both | 1.75M | 68.83% | 46.00% | 24.17% | +4.02% | −13.18% |

Costs are relative to the old fit in each section.
The new fit uses selective verification and PCG
throughout training. Only the last stage asks for
corrections. One pass also uses both improvements.
All rows use the same search scheduling, with indexed
list search in the long comparison only. The two
extended one-pass limits under each budget bracket
the row labeled **Spend savings**. The higher limit
costs at least as much as that row on both clocks.
It need not cover the original bill. Wrong counts
submitted errors as a percentage of all requests.

### What changed with the budget

* **Short.** Spending the savings from 50k to 200k
  gave +2.33 percentage points [0.98, 3.85] overall
  and +4.00 [1.42, 6.93] at 4+. Wrong answers rose
  by 3.50 points [1.67, 5.51]. CPU savings ranged
  from 0.54% to 2.86% across paired orders.
* **Against one pass.** One pass at 500k cost 7.30%
  less CPU and 16.71% less elapsed than the updated
  three stages at 200k. Relative to that one pass,
  three stages changed solves by −0.33 points
  [−2.11, 1.49] and errors by −2.00 [−3.81, −0.17]. The solve gap was
  −0.67 [−2.57, 1.24] against the costlier 800k.
  For context, comparing the affordable 500k directly
  to the original 50k after the fact gives +2.67
  [0.63, 4.84] overall, +4.67 [1.67, 8.01] at 4+
  and +5.50 [2.89, 8.13] wrong.
* **Long.** At 1M the new fit cut 9.31% to 10.20%
  CPU and 18.69% to 19.93% elapsed across orders.
  At 1.1M it still saved on both clocks, but solved
  exactly the same requests. The difference from
  one pass was +0.83 points [−0.89, 2.61] at 1.5M
  and +0.67 [−1.09, 2.49] at 1.75M. There is no
  clear solve advantage over one pass.
* **Repeated use.** In a projection after the run,
  pay for one fit and double deployment and grading
  times in each order. The 500k one-pass job would
  then cost **17.70% more CPU and 6.89% more elapsed**
  than three stages at 200k. In the long comparison
  one pass at 1.5M would cost 15.90% more CPU and
  11.85% more elapsed than three stages at 1M.
  These are estimates for identical workloads.
  Between those limits, remeasure.

### Checks and evidence

Within each comparison the largest affordable limits
under median CPU and elapsed were also affordable in
every paired order. Medians include all practice,
feedback, fitting, deployment and grading with warm
native builds. Only costs selected limits. The 95%
intervals resample generating programs together and
condition on those choices and fitted models. Several
comparisons share the same dev questions.

The new fit preserved 100% of programs and grades at
both original limits. Attempts agreed on 96.50% at
50k and 95.33% at 1M. The original fit also reproduced
archived answers and attempt counts, though internal
execution counts changed with the scheduler. Verified
training source exclusion, previous model arrays,
repeat decisions and independent grading. The locked
test stayed closed.

[Result table](../reports/learning-value-20261221/spending-on-deployment.png) ·
[Commands](../docs/GUIDE.md#compare-the-costs-of-complete-training-jobs).
See `d28eb-frozen.json`, `d28eb-results.json`,
`d28ebr-results.json`, `launch/d28ebgrid.py`,
`launch/d28ebreuse.py`, `launch/d28dytrain.py` and
`launch/d28dzcore.py`. 2026-12-29 Pacific.
