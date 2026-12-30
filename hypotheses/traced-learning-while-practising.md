# Can a cheap online learner make practice pay sooner?

## Before updating from counts alone

[Refitting the whole learner during
practice](traced-learning-before-finishing-practice.md#an-intermediate-fit-saves-attempts-but-takes-longer)
saved attempts and raised total elapsed time.
The important cost here is exploration. In
[one short job](traced-finding-an-output-transformation.md#prices-alone-tie-the-full-learner-on-reused-dev)
practice took about 61% of total CPU and the
final fit about 1.5%. Can an inexpensive policy
inside practice make better use of that budget?
Separate the learner that acquires examples from
the learner that uses them.

* Start with the ordinary primitive prices. Order
  the training sources by seeded shuffle (0), then
  refresh after 12.5%, 25% and 50% of sources.
  On verified first answers count primitive calls
  except reads. Add one vocabulary of prior mass
  with probabilities proportional to exp(−price/2).
  For the context version, also count calls for
  each combination of observed input types and
  output type on the first shown pair. Add one
  vocabulary of global probability mass. Use
  rounded clipped −2 log probability for search.
  No feature fit or function induction until the end.
* Keep the worker pool warm. Compare no change,
  global and contextual counts. Verify identical
  work on the shared start and exact reproduction
  by the no-change control, including the model.
  Apply the same full PCG fit with 96 functions
  to verified paths in original order. 100k
  lifted search with selective verification during
  practice, and 100k on **training tune** after it,
  with the ordinary 10% joins, delayed evaluation
  and call cache. No feedback during deployment.
  Check every grade independently. Record a first
  timing with warm builds and full costs.
* Predict the context learner reduces practice
  CPU by at least 5%, recovers more lessons and
  maintains tune accuracy. Advance either rule if
  it saves 5% practice CPU with no practice solve
  loss, at most half a point lost later and cheaper
  totals on both clocks, or gains a point on tune
  with positive 4+ and neither clock up over 3%.
  Require at most one point extra wrong. Refit
  survivors on excluded training sources before
  interpreting this as evidence of transfer. Test
  varying the order, and give the cheaper system
  extra deployment search to cover both clocks.
  No dev or locked test.

Local artifacts under `checkpoints/learning-value-20261221/`,
prefix `d28hg`. 2026-12-29 Pacific.

## Counting by type helps in practice but does not cut time

![Gradual updates to practice prices](../reports/learning-value-20261221/updating-during-practice.png)

**More verified lessons for about the same time.**
Updating the primitive frequencies for each
combination of input and output types raised
practice solves from 69.80% to 71.12%, a gain
of 1.32 points [0.15, 2.49]. At 4+ the gain was
3.09 points [0.82, 5.54]. This did not carry
over clearly to training tune. There, 74.91%
became 75.26%, +0.34 points [−1.09, 1.86].
Wrong answers fell from 17.87% to 17.18%.
Neither method qualified at this depth.

* Counting globally cut practice attempts by
  8.12% but cost 8.34% extra practice CPU.
  Counting by type cut attempts by 12.11% and
  executions by 13.48% while adding 0.48% to
  practice CPU. During search alone, CPU per
  execution rose about 15%. Earlier solutions
  do not necessarily imply cheaper work.
* Single timing in fixed, global, type order.
  Whole-job cost with types rose 0.61% CPU and
  0.79% elapsed. The estimates are for screening.
  Intervals resample source programs for a fixed
  training order and fixed models.
* All grades, choices on the shared start,
  count updates, costs by action, expression
  trees, vocabulary and model weights checked.
  The ordinary paths match the original. The
  fits omit the unused failure diagnostic.
  Related [finer counts](traced-counting-similar-requests.md)
  had lost in ungraded forward search.
* Registration `4a5fb3bc`. `d28hg-frozen.json`,
  `d28hg-results.json`, `launch/d28hggrid.py`,
  `launch/d28hgteach.py`, `launch/d28hgcell.sh`,
  `launch/d28hgread.py`. 2026-12-29 Pacific.

## Before halving the practice limit

Can the practice gain buy a **shorter course**?
The [shorter course with no changes to
prices](traced-predicting-practice-value.md#extending-inexpensive-practice-at-50k-kept-the-later-solve-rate)
lost 2.63 solve points during practice and
0.49 later. With a different learner the extra
successes on longer programs could matter more.
Test collecting equivalent lessons with less work.

* Use the same comparison as above, keeping 100k
  deployment but moving practice to 50k. Compare
  a fixed policy and the type learner. Keep the
  same source order, count updates, full final fit
  and ordinary search. Recompute and audit both.
  Use the fixed 100k practice above as a descriptive
  reference. Measure tune as well as practice.
* Predict type counts at 50k recover at least
  half the practice gap between fixed 50k and
  100k and retain the tune solve rate of 100k.
  Advance if that holds with at least 10% lower
  training CPU and elapsed than 100k, 0.50 points
  more tune solves than 50k fixed and no more than
  half a point extra wrong vs either. Require
  improvement on 4+ vs 50k fixed. Confirm with
  fresh timings, varied order, excluded sources
  and reinvestment before dev. No dev or test.
  Prefix `d28hh`. 2026-12-29 Pacific.

## Shorter practice ties with and without updates

![Training at half the earlier depth](../reports/learning-value-20261221/counts-at-half-depth.png)

**Keep ordinary practice.** At 50k, the learner
using counts by type recovered 44.44% of the
practice loss to 100k, below the 50% target.
It improved verified practice from 67.17% to
68.34% and 4+ from 46.77% to 49.86%. The
tune policies tied at 74.23% [difference
−2.14, +2.10 points] despite differing
submissions on 21.31%. The type learner
lost 0.88 points on 4+ and reduced errors
from 17.87% to 17.53%.

Training with types saved 34.66% CPU and
28.90% elapsed against the previous 100k
reference. Relative to fixed 50k the total
bills grew by 0.74% and 1.28% respectively.
One timing each, types first this time.
Warm builds. Same verification and price
checks as above including replay of the
shared start, fitted policies and grades.
No confirmation or dev. Registration
`723f102f`, `d28hh-frozen.json`,
`d28hh-results.json`, `launch/d28hhteach.py`,
`launch/d28hhcell.sh`, `launch/d28hhgrid.py`
and `launch/d28hhread.py`. 2026-12-29 Pacific.

## Before charging for costly exploration during practice

[Counting successful calls](#counting-by-type-helps-in-practice-but-does-not-cut-time)
gave better lessons at the cost of more work
per execution. [Measuring costs](traced-pricing-execution.md#paying-attention-to-execution-saves-time-and-loses-longer-solutions)
and charging for them at deployment lost
longer solutions. Try changing the training
explorer alone. Keep its acquired skills
available at full strength whenever the
student needs them. Expensive operations
account for [more of the bill in practice](traced-specializing-execution.md#the-expensive-operations-change-after-practice).

* Repeat the 100k comparison on training,
  shared seeded start and refreshes at
  12.5%, 25% and 50% of sources as above.
  Keep track of uncached calls and fuel
  charged, including failed calls. For each
  operation use the mean of 16 plus fuel
  per miss, smoothing with 32 calls at the
  pooled mean. Divide the estimated frequency
  by the square root of this cost before
  normalizing and pricing. Primary version
  uses the counts by type. Also try the
  original prior alone with that correction
  (preserve its original price scale by
  taking the ratio to the pooled cost).
* Compare ordinary practice, counts by type
  alone and both cost variants. As a control
  use type counts and replace observed fuel
  per miss by expanded body length with the
  same additive 16. Charge measurement,
  refreshes, final fit and deployment. All
  use selective verification, PCG and the
  same training and deployment settings as
  above. Rebuild prices and the final models,
  check the shared start and independent
  grades. Use tune for the 100k deployment.
* Expect the primary variant to save 10%
  of ordinary practice CPU while keeping
  practice accuracy. Advance a cost rule
  if both total clocks fall at least 5%,
  with at most 0.50 points lost overall
  and one point lost at 4+ on tune, and
  no more than one point extra wrong.
  Repeat on excluded sources with matched
  budgets before considering dev. No locked
  test. Prefix `d28ip`. 2026-12-29 Pacific.

## Both combined rules retain the tune score

![Learning the price of exploration](../reports/learning-value-20261221/charging-for-practice.png)

**Test the savings at matched cost.** The
rule using type counts and actual work saved
22.64% of practice CPU. It lost 0.97 solve
points during practice. Later the policies
tied on training tune at 74.91%, difference
interval [−2.29, +2.36] points. The simpler
length rule tied too [−2.35, +2.37]. These
estimates still allow material losses.

| Practice rule | Practice solved | Tune solved | Tune 4+ | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Original | 69.80% | 74.91% | 67.26% | 17.87% | Same | Same |
| Counts by type | 71.12% | 75.26% | 68.14% | 17.18% | +0.79% | +0.30% |
| Actual work alone | 65.42% | 72.85% | 64.60% | 18.21% | −32.01% | −28.32% |
| Counts and length | 70.09% | 74.91% | 67.26% | 17.18% | −15.80% | −13.77% |
| Counts and actual work | 68.83% | 74.91% | 66.37% | 16.84% | −19.83% | −17.49% |

* Training order zero. One timing per rule
  including deployment. The length estimate
  saved 17.37% of practice CPU. Charging
  for work without using successful calls
  lost 2.06 points on tune [−4.04, −0.34].
  Its different normalization is a caveat.
* Verified the initial cost observations
  against the previous independent profile,
  reconstructed the prices and fitted models
  from the archives, checked original and
  type-only decisions against the earlier
  runs and regraded all attempts.
* Registration `913312cc`. See
  `d28ip-frozen.json`, `d28ip-results.json`,
  `launch/d28ipgrid.py`, `launch/d28ipteach.py`,
  `launch/d28ipentry.py`, `launch/d28ipcell.sh`,
  `launch/d28ipcreate.py` and
  `launch/d28ipread.py`. 2026-12-29 Pacific.

## Before spending the savings on excluded sources

* Repeat ordinary practice, counts with
  measured cost (primary) and counts with
  length. Add length alone using the same
  normalization as counts and length, with
  only the original prior. Start all rules
  with the same original prices. Same 100k
  practice, full fit and milestones. Each
  training complement sees only its own
  sources. Shuffle them with seeds 0, 1
  and 2. Rotate timing order. Recheck the
  practice updates and regrade both stages.
* Compare 100k deployment for all. For each
  alternative separately, also test 110k,
  125k, 150k, 175k, 200k and then increments
  of 50k until both total clocks cover ordinary
  100k. Freeze by time alone. Pool folds
  within each seed, then take medians. Use
  the longest initial sequence under both
  median costs. Report the stricter limit
  affordable for every seed as well.
* Predict at least 0.50 points gained on
  excluded requests by spending the savings
  with measured costs. Compare the two
  acquisition rules with each other and
  length alone. Resample by source, keeping
  all seeds together. Prefer the simpler
  method at a tie. Advance for more solves
  if at least 0.50 points are gained over
  ordinary, lower bound above zero, 4+
  nondecreasing and wrong up at most one.
  Also consider efficiency at 100k if each
  clock falls 10% at the median, cheaper
  every seed, solve estimate nondecreasing
  with lower bound above −0.50 points,
  4+ down at most 0.50 and wrong up at most
  0.50. Require no cheaper control with
  higher solve rate before a dev test.
  No dev or locked test here. Prefix
  `d28iq`. 2026-12-29 Pacific.

## Learning the cost buys more search with an uncertain solve gain

![Cost of exploration and solve rates on excluded sources](../reports/learning-value-20261221/spending-exploration-savings.png)

**The time saving replicated. Keep the
original dev recipe.** Using measured work
with successful call counts reduced training
CPU by 20.91% and elapsed time by 16.82%.
Using length with counts saved 13.65% and
10.71%. Length alone saved 8.62% and 7.45%.
The extra search from measured work gained
0.52 points [−0.25, +1.31] over ordinary
practice, missing the positive lower bound.

| Practice and deployment | Solved | 4+ | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|
| Original 100k | 75.74% | 61.52% | 17.29% | Same | Same |
| Length alone 100k | 75.89% | 61.56% | 17.21% | −6.39% | −5.99% |
| Counts and length 100k | 75.43% | 61.28% | 17.49% | −10.52% | −8.79% |
| Counts and measured work 100k | 75.68% | 61.24% | 17.36% | −15.23% | −12.98% |
| Length alone 125k | 76.07% | 61.80% | 17.31% | −2.07% | −2.33% |
| Counts and length 150k | 75.86% | 61.99% | 17.86% | −2.51% | −2.08% |
| Counts and measured work 175k | 76.15% | 62.03% | 17.96% | −4.15% | −3.39% |
| Counts and measured work 200k | 76.26% | 62.08% | 18.02% | −0.42% | −0.19% |

* At 100k measured work changed solves by
  −0.06 points [−0.81, +0.69]. Every order
  could afford 175k, gaining 0.41 points
  [−0.36, +1.19]. Only the medians could
  afford 200k. The other methods kept the
  same limits under the stricter comparison.
  At 250k the gain of 0.81 [0.02, 1.63] came
  with 5.59% **more** CPU and 4.79% more
  elapsed time than ordinary 100k.
* With each method at its median affordable
  limit, measured work beat counts with
  length by 0.41 points [0.05, 0.77]. That
  comparison fell to 0.29 [−0.06, 0.65] at
  the stricter limits. Against length alone
  the gains were 0.19 [−0.45, 0.87] and
  0.08 [−0.57, 0.76]. No clear advantage
  over that simple control.
* All learners used the same final fit.
  Length alone still used the original
  prior and learned the final policy. It
  did not update frequencies during practice.
  Rebuilt earlier schedules, models and total
  costs. Rechecked source exclusions, search
  controls and all grades. Intervals resample
  source programs, keeping training orders
  together. No dev or test.
* Registration `7d9a23e9`. See
  `d28iq-frozen.json`, `d28iq-results.json`,
  `launch/d28iqgrid.py`, `launch/d28iqteach.py`,
  `launch/d28iqcell.sh`, `launch/d28iqentry.py`
  and `launch/d28iqscore.py`. 2026-12-29 Pacific.

## Before learning what to practice and when to stop together

In the ordinary solver, the explorer pays
to obtain lessons and the final solver pays
to use them. [Verifying early answers](traced-pricing-answers.md#public-commands-reproduce-the-answers-and-most-of-the-savings)
cuts costs in both. The useful early answers
might be exactly the ones that [changing
prices during practice](#learning-the-cost-buys-more-search-with-an-uncertain-solve-gain)
would have made cheaper. **Do the two
decisions still help together?**

* Return to the intact machine. Use the same
  count updates by input and output types
  on solved tasks. Divide the resulting
  frequencies by the square root of estimated
  execution cost. Use the same initial prices,
  source ordering seeds, updates, fuel
  accounting, smoothing and 100k limit as
  `d28iq`. Use the public type probes,
  selective verification, early joins and
  verified exits during practice. Learn prices,
  96 functions and when to stop in one PCG
  training job from the resulting practice.
  Do not discount expensive calls separately
  at deployment.
* Compare learning when to stop alone, the
  combination using the measured cost,
  ignoring cost while updating counts,
  and using only the original prior with
  the length correction. Use the original
  100k ordinary practice and deployment
  without either intervention as the budget.
  Keep the same batches and process overhead
  for the changing practice policies. Check
  the public stopping recipe for agreement.
* On training tune measure 100k and 250k
  deployment. Use the stopping decision on
  direct questions only. Check learned costs,
  verify early decisions, total charged work,
  repeatability of fixed controls, training
  exclusions and grades. Average over practice
  orders. Include discovery, practice, model
  fitting, search and grading. Costs on tune
  are diagnostic because the deployment size
  matters.
* Predict that 100k with the combination
  saves at least 8% CPU and elapsed versus
  learning when to stop alone with no more
  than half a point lost. Expect 250k to
  fit both clocks against ordinary 100k
  with at least half a point gained overall,
  a gain at 4+ and under two points more
  wrong. If both tests pass, proceed to a
  whole-job comparison on excluded sources,
  retaining the length control. No dev or
  locked test here. Prefix `d28md`.
  2026-12-30 Pacific.

## Cheaper practice lost too much at the shorter limit

![Practice with both updates and early decisions](../reports/learning-value-20261221/paying-for-two-learning-rules.png)

**Use the original prices during practice.**
At 100k learning which actions were cheap
saved 19.98% CPU and 12.29% elapsed versus
learning when to stop alone. It also lost
0.80 points, beyond the half point allowance.
Increasing the deployment limit to 250k
restored the average. The range across orders
remained wide, 74.91% to 76.63% with cost
updates versus 75.60% every time without them.

| Rule with early exits | Practice | Tune at 100k | Tune at 250k | 4+ at 250k | Wrong at 250k |
|---|---:|---:|---:|---:|---:|
| Original | 70.04% | 75.26% | 75.60% | 68.14% | 17.18% |
| Length | 69.59% | 73.88% | 74.80% | 68.44% | 18.21% |
| Counts by type | 71.00% | 74.23% | 75.14% | 66.96% | 18.44% |
| Counts and cost | 68.92% | 74.46% | 75.60% | 67.85% | 17.98% |

* Against the ordinary 100k job without early
  checks, 250k with cost updates gained 0.69
  points from 74.91%, improved at 4+ from
  67.26% and increased wrong answers from
  17.87%. It used 30.78% less CPU and 20.57%
  less elapsed, passing this part of the
  screen. The score counts wrong answers as
  a share of all requests. Medians include
  practice, fitting, deployment and grading.
  This cost balance depends on the amount
  of deployment.
* Maximizing practice solves alone would
  pick the type counts. At 100k that gives
  the weakest 4+ performance at 64.60%
  versus 67.26% for original prices. A
  useful follow-up would keep the early
  lessons fixed and vary which additional
  lessons to buy using estimates of their
  value to a subsequent solver.
* Independently reconstructed all price
  updates from solved paths and execution
  logs. Checked fixed controls against the
  public solver, model arrays, exclusion,
  attempts, verified practice decisions and
  fitted deployment decisions. Regraded all
  programs. Native builds warm. Training
  tune only. No dev or locked test.
* Registration `2e8268fd`. In
  `checkpoints/learning-value-20261221/` see
  `d28md-bills.json`, `d28md-results.json`,
  `d28md.log`, `launch/d28mdcreate.py`,
  `launch/d28mdentry.py`, `launch/d28iqteach.py`
  and `launch/d28mdgrid.py`. 2026-12-30 Pacific.
