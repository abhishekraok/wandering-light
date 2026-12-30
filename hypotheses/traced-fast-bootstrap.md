# Can shallow search pay for learning in a single batch?

## Before running, 2026-12-20 Pacific

[Charging training to a single pass](traced-fragment-search.md#when-training-counts-against-the-budget)
removed the gain even for the 1,024-attempt teacher. Two changes could
reverse this. First, mine just long enough for cheap solutions and use
the matches on shown examples directly as noisy training trajectories.
Second, let training and evaluation share a compiled solver in one
process. Keep the per-problem policy, no library induction. This tests
whether simple questions teach transferable search preferences, related
to the bootstrap training of [Levin tree search with context models](https://arxiv.org/abs/2305.16945).

Use [delayed execution](traced-open-search.md#delaying-execution-on-traced-dev)
for everyone, including the learner's fixed-price mining searches.
Use lifted words and the 10% join reservation. Take only non-tuning
training groups. Try 128 and 512 attempts on a deterministic 25% or
100% of the mining groups. Include 2,048 on the subset. Fit the
same task-conditional log-linear word model using a short NumPy
optimization to avoid another runtime on startup. Try regularization
4 and 16, with 16 as default. Compare to using the hidden training
grader to filter matches, to marginal word counts and to fixed prices.
A model sees only its training split before being frozen. Even weak
labels come from training alone. A graded result always uses hidden
checks. No grade or earlier evaluation problem may update the solver.

Use 10k attempts and 20 ms with a 50k ceiling on tune. Count the full
process from startup through solver compilation, mining, fitting,
checkpoint serialization, solving and grading. Separately record
training time and call times. Pin all cells to the same cores, use
separate fresh processes and a strict 12 GB job limit. No cached
teacher, no previous models. Give the fixed-price solver 15k, 20k,
25k and 30k if needed, and 30, 40 or 60 ms if needed. Use the first
larger budget covering median CPU **and** elapsed time. Repeat
finalists in alternating order to check cost noise. Extend the
control ladder if necessary and report changes of ranking.
A second comparison based on CPU alone can diagnose startup overhead.

I predict that a small cheap teacher captures much of the short-budget
gain and can beat a cold control by 2 percentage points even after
the control spends the cost of learning. Require a positive gain on
tune at equal or lower full cost and a positive 4+ step change at
one matched comparison before dev. Prefer the least training compute
within 1 point of the best gain. Check held-out training groups and
a policy fitted on KodCode only. Measure 4+ steps and generalization
beyond whole-program replay where possible. Freeze the recipe and
control ladder before dev. Use paired source intervals on ordinary
solve rates, and reserve the locked test. Evidence under
`checkpoints/traced-open-20261220/` with code in `launch/` for pilots.

## Shallow training on tune

None of the first recipes wins on CPU after training. The best
10k point estimate from the unverified 128-attempt teacher is
62.89% with 10.11 s of total CPU. The fixed policy at 15k uses
9.20 s for 62.89% and 20k takes 10.28 s for 63.92%. At 20 ms,
128-attempt training reaches 61.51%, costing 9.03 CPU s against
63.23% with 9.08 s at 40 ms fixed. Verifying the 512-attempt labels
improves the 20 ms score from 61.86% to 63.92% but raises CPU
from 11.20 s to 16.67 s. The smaller regularizer does worse.
See `launch/{boot.py,bootstrap-pilot.sh}`, `bp-*.json`,
`bp-*.time`, `bp-*.npz` and `bp-*.mined.jsonl`.

**Clock caveat.** Whole-process elapsed time reported by GNU time
occasionally runs below the sum of sequential intervals measured
with the monotonic clock. For example, the 128-attempt 10k run
above reports 2.75 s elapsed but compilation, learning and the
evaluation loop alone sum to 3.95 s. Treat single-run whole-job
elapsed comparisons here and in the earlier records with caution.
The solve clocks, deadlines, CPU, attempt and grading checks use
independent measurements. For prospective cold comparisons also
wrap each command in monotonic time outside the fresh process.

## Checking the data before fitting

Use extra **training** pairs to avoid fitting easy shortcuts.
Search on the shown pairs and a spread of additional training
examples up to the native input limit. Still compute each training
feature vector on the shown pairs only. This trades a cheap
screen for the cost of full filtering. Compare ordinary weak
and extra-pair teachers. Try using the original unlifted teacher
vocabulary (lifted words keep fixed prices at inference), a
regularizer of 32 and interpolation toward the fixed costs.
Test whether refitting a small library of abstractions from
these programs pays for its induction time. Include marginal
prices. Do not expose any hidden evaluation data to the solver.

Screen on tune with 128 or 512 attempts on all mining groups
or 25%, 10k and 20 ms. Also try a 5k cap, a 10 ms deadline
and 25k attempts to vary the fraction of compute devoted to
fitting. Compare fixed on a ladder at 2.5k or 5k increments
to 40k, or deadlines up to 100 ms. Drop uncompetitive variants
before expanding the grid. Use the same end-to-end criteria.
If the training cost is marginal for the smaller tune batch,
also test in matched batches on the held-out training folds,
which are closer in size to dev. These become a separate
confirmation criterion only if the gain is at least 2 points
on pooled ordinary solve rate and positive at 4+ steps once
both costs are covered. Use a common budget per fold. No
training or mining on the evaluation fold.

## Cheap labels and interpolation on tune

Using additional pairs as a filter helps at 10k. Searching
for 512 attempts on a quarter of mining groups gets 64.26%
at 10.83 CPU s. Learning functions as well scores 63.92%
at 10.69 s. The fixed 25k solver reaches 64.95% in 11.80 s.
Blending 60% learned prices with 40% fixed gives 64.95%
in 10.31 CPU s and 4.06 s elapsed, tying fixed at 25k
(11.47 CPU s, 4.11 s elapsed, both at 46.02% on 4+ steps).
A 128-attempt teacher on the shown pairs of all mining groups
reaches 64.60% for 10.16 CPU s and 4.12 s elapsed. At 20 ms
that teacher reaches 63.92% in 9.02 CPU s and 3.96 s elapsed.
Fixed at 50 ms gets 64.60% in 9.92 CPU s and 3.87 s elapsed.
At 5k, 25k and 10 ms none of the interpolated policies wins
on both costs either. All scores use a separate grader. The
interpolation sweep replays with 100% agreement. Monotonic
time confirms occasional GNU elapsed jumps even in short runs.
Evidence in `launch/{boot2.py,boot-extra.sh,boot-mix.sh,watch.py}`,
`b2-*`, `b3-*`, `audit-b3.json` under the campaign directory.

**Predeclared held-out group check.** Carry the 25%, 512-attempt
extra-pair and 100%, 128-attempt shown-only recipes forward at
10k. Include the latter at 20 ms. Use 60% interpolation, base
teacher vocabulary, regularization 16, no function library.
Train separately from scratch for each fold, including a KodCode
to other sources transfer run. Compare fixed at 10k, 12.5k, 15k,
17.5k, 20k and if needed 25k and 30k, and 20 through 50 ms in
10 ms steps. Compare summed cold CPU and elapsed time across the
ordinary folds, extending the ladder as needed. The +2 point
and positive long-program gate above still applies. Only repeat
if a conclusion depends on timing. Do not open dev on a negative.

## Single-pass results outside the fitting groups

**No cold win.** On pooled held-out training groups the cheap teacher
helps with fixed attempts. At 10k, fixed prices score 60.20%,
the 128-attempt teacher scores 62.79%, and the extra-pair teacher
scores 62.64%. Spending the training budget on additional fixed
search closes the gap.

| Training and solving | Pooled solve | 4+ steps | CPU s | Elapsed s |
|---|---:|---:|---:|---:|
| Fixed 12.5k | 61.47% | 37.22% | 52.89 | 15.31 |
| Fixed 15k | 62.40% | 38.90% | 55.37 | 15.49 |
| Fixed 17.5k | 62.98% | 40.31% | 60.57 | 15.84 |
| Fixed 25k | 64.98% | 43.54% | 68.97 | 16.74 |
| Shown-only 10k | 62.79% | 40.17% | 55.10 | 15.68 |
| Extra pairs 10k | 62.64% | 40.45% | 56.44 | 15.86 |
| Fixed 30 ms | 62.10% | 38.06% | 50.92 | 14.78 |
| Shown-only 20 ms | 61.71% | 38.06% | 46.90 | 14.63 |

On the first covering budgets the differences are −0.19 points
(95% grouped interval −1.37 to +0.97), −2.34 (−3.54 to −1.16)
and −0.39 (−1.54 to +0.75), respectively. Covering elapsed
time is noisy, especially 15.84 vs 15.86 s. Even using 12.5k
fixed would miss the +2 point requirement for both 10k learners.
The 20 ms version misses it even against 20 ms fixed (60.45%).
Some runs overlapped deterministic [constant inference](traced-literal-invention.md)
on disjoint cores. No result near the decision boundary.

Trained only on KodCode, the 128-attempt variant scores 79.44%
on the remaining sources vs 77.75% fixed at 30k. The corresponding
elapsed times differ by 0.01 s, and 40k fixed already reaches
79.44%. The extra-pair teacher ties 35k fixed at 78.59%. With
deadlines, 79.15% vs 75.77% fixed at 40 ms. The long slice
is sparse and flat at 50.00% throughout. This transfer check
cannot rescue the pooled comparison. Stop before dev.

All independent regrades agree. See `launch/{boot-folds.sh,boot-extend.sh,bootcomp.py}`,
`bf*-*.{json,rows.jsonl,monotonic.json}`, `bf-grouped.json` and
`audit-bf*.json` in the campaign directory.

## Before asking when learning first pays for itself

[Cheap training](#single-pass-results-outside-the-fitting-groups)
once lost to spending more on fixed search.
Since then the learner can [create and price
its own operations in one pass](traced-practice-horizon.md),
[check its practice economically](traced-selective-verification.md)
and [learn which early answers to trust](traced-pricing-answers.md).
Does this whole system earn its training bill
when used once on a small job? How little
practice would suffice?

* Use training only, rotating the excluded
  source groups. No overlap by source within
  a job. The reference clock is **20k** fixed
  practice with selective verification and
  output kind probes (`--student-attempts 0`),
  then the combined learner at **50k**.
  Fit 96 functions, PCG with penalty 16 and
  the early stopping model as before. Use
  lifted calls, delay and cache, 10% joins,
  refined lookups, indexed questions with
  10% reserve and affine completion.
* Give the very same extra questions and
  completion to a solver that never practises.
  Use kind probes and try both always taking
  the early join and waiting, separately.
  No learned functions or learned prices.
  Give the cheaper job extra search until
  it covers **both** median CPU and median
  elapsed of the entire reference. Also check
  the largest limit fitting both clocks. Start
  at 100k and use the ladder below. Include
  fixed 50k for orientation.
* Separately cut the 20k practice to 2k.
  Try stopping there, or letting that learner
  finish the unanswered problems and rejected
  joins with a fresh 10k. Rebuild from verified
  paths at the end. Charge for both fits. Keep
  the already tested 20k plus 10k handoff as
  a longer comparison. Compare each at 50k
  and the largest tested limit fitting the
  reference. Measure full 100k practice and
  the usual combined solver at 200k for
  perspective on the budget.
* Ladder in thousands of attempts per request
  is 2, 5, 10, 20, 30, 40, 50, 75, 100, 125,
  150, 200, 250, 300, 400, 500 then double.
  For practice variants from 50k step up or
  down to the first change in affordability.
  For fixed search step until the first
  covering limit in addition to finding the
  affordability boundary. Use separate
  processes with warmed builds, one job
  per fold and repeat, rotate orders, include
  startup, every stage, fitting, new words,
  search and grading. Sum across folds then
  use medians. Freeze limits before reading
  scores. Report sensitivity to order, check
  regenerated models and independently grade.
* Expect the 20k learner to beat **both**
  covering fixed controls by at least two
  points overall with a positive lower 95%
  bound by generating program and higher 4+.
  Require those tests for a dev comparison.
  Among learners prefer the shorter practice
  only if it gains 0.50 points with a positive
  lower bound, higher 4+ and at most 0.50
  points more wrong at the affordable limit.
  Otherwise keep the reference. No development
  or locked test during this screen. Prefix
  `d28pq`. 2026-12-30 Pacific.

## Short practice leads inside the budget but misses the stronger check

![Paying for learning on a small job](../reports/learning-value-20261221/price-of-a-short-practice.png)

**Keep the 20k practice recipe for this small
job on excluded training sources.** At 50k it
solved 75.11%. At the largest tested limits
fitting both clocks, it beat fixed search by
1.32 points [+0.05, +2.59] when waiting, and
2.00 [+0.73, +3.28] when taking early answers.
At the first fixed limits that **covered both
clocks** its leads fell to 0.54 [−0.73, +1.81]
and 1.17 [−0.05, +2.43]. Neither clears the
registered two points with a positive lower
bound. No dev run.

| Practice | Deployment | Solved | 4+ | Wrong | CPU used | Elapsed used |
|---|---:|---:|---:|---:|---:|---:|
| 20k | 50k | **75.11%** | **59.41%** | 17.78% | 100.00% | 100.00% |
| 2k | 125k | 73.75% | 56.74% | 19.53% | 98.73% | 95.95% |
| 2k then 10k | 20k | 72.53% | 55.20% | 17.34% | 85.67% | 99.75% |
| Fixed, wait | 150k | 73.79% | 55.76% | 19.34% | 94.70% | 74.75% |
| Fixed, take early | 250k | 73.11% | 53.79% | 20.94% | 98.41% | 77.81% |
| Fixed, wait | 300k | 74.57% | 57.44% | 20.07% | 138.22% | 106.55% |
| Fixed, take early | 400k | 73.94% | 56.04% | 20.99% | 136.44% | 108.68% |
| 100k | 200k | 77.30% | 64.89% | 18.31% | 191.52% | 166.35% |

* Even against the more expensive fixed
  controls, 20k practice lowered wrong
  answers by 2.29 points [1.02, 3.57] and
  3.21 [1.96, 4.52]. At the same 50k
  deployment limit fixed search solved 71.36%
  waiting and 70.29% taking early answers.
  The comparison includes identical reserves
  for indexed questions and affine completion.
* Practice and fitting took 42.17% of reference
  CPU and 53.97% of elapsed by median ratios.
  With just 2k practice the loss at the same
  50k was 3.07 points [1.96, 4.18]. More search
  left a loss of 1.36 [0.29, 2.46] and 2.67
  [0.29, 5.09] on 4+. Letting the learner
  practise again after 2k reached 74.23%
  at 50k but cost 8.86% extra elapsed. Doing
  so after 20k reached 76.04% at 50k and cost
  16.44% extra CPU and 25.55% extra elapsed.
  Even dropping deployment to 2k missed elapsed
  by 6.65% with that second fit.
* Against 100k practice and 200k deployment,
  the small reference used 52.21% of CPU and
  60.11% of elapsed with 2.19 points fewer
  solves [1.22, 3.19]. The intervals pair by
  source. The timing ratios compare medians
  after summing folds per rotation. The affordable
  fixed limits fit every rotation and the
  covering limits exceeded both clocks in each.
  The short 2k variants exceeded CPU by up to
  0.52% or elapsed by up to 0.31% in a rotation.
* Registration `d6e39d6b`. A single fold score
  was visible in a progress log while the
  registered schedule was already running.
  The scheduler used clocks alone. All limits
  were frozen before analysis. Reconstructed
  the fits, checked search decisions and
  independently regraded all outputs. The
  terminal watcher closed early during audit.
  The capped service finished successfully.
  See `checkpoints/learning-value-20261221/`
  for `d28pq-frozen.json`, `d28pq-results.json`,
  `d28pqcheck.log`, `study-d28pqcheck.log`,
  `launch/d28pqgrid.py` and `launch/d28pqcheck.py`.
  2026-12-30 Pacific.
