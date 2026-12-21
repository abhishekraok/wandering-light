# Learning new functions after discarding old answers

## Before the experiment, 2026-12-21 Pacific

The [small learner](traced-stream-statistics.md) keeps fixed
statistics for a fixed action set. The [function learner](traced-open-search.md)
goes back over earlier solutions when new functions arrive.
Can a solver keep inventing operations with bounded memory,
without needing to go back to earlier tasks, answers or grades?
This is complementary to [transferring to new actions by
executing them](action-effect-ranking.md).

Use the existing [typed subtree generator](../experiments/traced_fragments/library.py)
on the current answer only. For each reusable pattern of up
to eight tokens, including its holes, update a counter at most
once per problem. Use a bounded table following
[Misra and Gries](https://people.csail.mit.edu/moitra/docs/6854notes4.pdf#page=6).
When full, an unseen item decrements all counters and evicts
those that reach zero. Each surviving entry remembers the
number of matches and sum of question vectors since insertion.
The eviction counter is separate. No old answer or question
is needed to promote a pattern to an action.

Select by estimated compression savings as in the original
learner. Score a new action from its support and feature sum
using the same centered ridge projection as the old ones.
Keep the covariance of the original observations. New events
can overlap one another, so compare giving them full or half
weight, using frequency alone and just assigning a default
price. Start with a candidate table four times the library
limit of 96. Also check a table of the same size as the limit
and one sixteen times as large. Report actual numerical memory,
with template storage separate. The number and description
length of patterns are bounded. The benchmark still stores
requests for evaluation.

First, rebuild the halfway snapshot of the anonymous ungraded
order 0 ridge stream. Replay its own submissions in order once,
filtering out all grades. Require identical base statistics
and reproduce the original predictor when the table is disabled.
Compare the same history without functions and a full archive
refit with functions on the same paths. Use 10k and 50k on
tune with 10% joins and delayed execution. Check the standard
features as well. No dev or locked-test selection.

I expect at least +1 point or 10% less solver CPU and wall
at no accuracy loss on one budget with no loss over a point
on the other. Prefer the smaller table and full weight if
close. Check eligible designs with a 20 ms screen and
excluded training groups at 50k. Require a paired 95%
interval above zero by source and positive change on 4+ to
claim an accuracy gain. Check first encounters across orders
including the cost of the bounded update if promising. Pay
for larger controls as needed in 25%, 50%, 100% increments
to cover both CPU and elapsed. The primary interest is a
portable way to grow a vocabulary without an answer archive.
Evidence in `checkpoints/traced-open-20261220/` in the main
checkout.

## Predicting new actions from one pass of first answers

**On tuning groups the standard representation works
even when the candidate table fills.** The larger table
helps both encoders, but never fills on this training prefix.
Those runs test the projection and the lack of replay.
They give no evidence about eviction. Disabling candidates
reproduced the corresponding frozen predictor exactly.
The sufficient statistics for original actions were
identical with and without the new candidates.

| Candidate table relative to library limit | Relations, 10k | Relations, 50k | Standard, 10k | Standard, 50k |
|---|---:|---:|---:|---:|
| No functions | 64.95% | 68.73% | 65.29% | 68.04% |
| Same size | 64.60% | 68.04% | 65.29% | 68.04% |
| 4× | 64.60% | 68.04% | 67.70% | 69.42% |
| 4×, half mass | 63.57% | 66.67% | 65.98% | 68.38% |
| 4×, count-based price | 63.57% | 67.01% | 65.98% | 68.38% |
| 4×, constant price | 63.57% | 67.01% | 65.29% | 67.70% |
| 16× | **65.98%** | **70.10%** | 67.01% | **69.76%** |
| Refit with full history | 66.67% | 71.13% | 66.67% | 69.76% |

At 50k the relations learner with the largest table moves
4+ from 55.75% to 59.29% and uses 9.58 CPU seconds vs 10.82
with no new actions. Standard with 4× moves 53.98% to
54.87% in 10.39 CPU seconds vs 10.49. Each refit uses
the same first answers as its corresponding alternatives.

At 4×, evictions leave 51.04% of the final library slots
filled for relations, 54.17% for standard. Learning state
at peak table occupancy uses 0.694 MiB and 1.202 MiB
respectively (feature arrays and 64-bit counter equivalents).
The final pattern keys use another 15.10 KiB and 14.29 KiB
as JSON. At 16× peak occupancy is 91.41% and 89.00%,
requiring 1.690 and 2.710 MiB plus 64.48 and 62.89 KiB of
keys at the end. This excludes object overhead, the current
task and the compiled policy. All grades agreed on replay.
See `launch/{bounded-invention.sh,bounded.py,bounded-fit.py}`,
`bk{r,s}-checks.json`, `bk{r,s}-*.npz`, the associated rows
and `audit-bk.json`. Continue with 16× for relations, 4×
and 16× for standard.

## When should a function become available?

The learner need not keep its original answers, even after
it changes the action set. Each new function has a definition
in the original language. Expand the calls in **just the current
submission** and immediately update the same statistics.
The next update can change or remove functions. A learned
function ID is local to the batch where it can be used.
This also avoids stale keys when a definition changes.

Use the eligible designs on first encounters from equal
prices and ungraded answers. Use the
[doubling schedule](traced-stream-statistics.md#can-the-learner-run-without-knowing-the-length-of-the-stream)
if the simpler schedule passes its retention test, otherwise
the original fractional schedule. Compare induction at
every update to waiting until halfway on the fractional
schedule. On doubling, compare to waiting for support by
requiring past question groups to reach the candidate
table size. No future length enters that rule. Compare
to the same schedule learning prices only. Check expansions
by replaying the resulting expression on the shown examples.
Compare prices and programs to their frozen copies on the
first common batches. Include the time to expand and fit.
No grades feed back into the solver.

Predict that earlier access improves the second half over
the delayed version. For a first-order screen require at
least half a point overall or 10% less CPU with at most
half a point loss. For the simpler representation also check
against the standard control. If promising repeat shuffles
and require a positive paired interval on the full stream
and positive 4+ change over the price learner at covered
cost. Include a comparison to the strong given table and its
larger search budgets. If the second-half gain fails,
report it. The primary interest is a live learner without
an answer archive.

## Transfer with actual evictions

Both representations pass the tuning deadline screen.
Summing the paired repetitions at 20 ms gives 62.20% to
64.43% for the relations learner at 16× capacity. Standard
moves from 63.57% to 65.81% at 4× or 66.32% at 16×.
Refitting from a complete archive reaches 66.32% and
65.81% respectively. No late return received credit.

The harder check uses [excluded source groups](traced-open-search.md)
at 50k. Use the same `gk*-collect` histories of ungraded
submissions for all updates within a fold. The solver that
produced those histories used ordinary refits on its previous
answers. Only the new learner gets one pass through them.
Columns for CPU and wall include only solver calls, relative
to the corresponding price learner.

| Features and update | Solved | 4+ | Change in points [95%] | CPU | Wall |
|---|---:|---:|---:|---:|---:|
| Relations, price only | 72.53% | 55.06% | — | — | — |
| Relations, 16× | **73.60%** | 57.02% | +1.07 [0.15, 1.99] | −2.25% | −2.53% |
| Relations, archive | 73.40% | 57.44% | +0.88 [−0.24, 2.00] | −9.86% | −10.22% |
| Standard, price only | 73.06% | 56.32% | — | — | — |
| Standard, 4× | 73.79% | 58.29% | +0.73 [−0.10, 1.56] | −2.20% | −2.34% |
| Standard, 16× | **74.04%** | 58.57% | +0.97 [0.10, 1.83] | −3.59% | −3.91% |
| Standard, archive | 73.65% | 57.72% | +0.58 [−0.50, 1.65] | −15.22% | −15.52% |

The larger candidate table now fills and evicts on every
fold. At 16×, both paired intervals by source exclude zero
and 4+ improves. The full evaluation jobs including setup
and grading cost less on both clocks too. The change is
modest, and the archived refit is cheaper at solve time.
There is no evidence here that bounded estimation is better
than a full refit. The gain is against learning only the
prices from the same paths.

On other training families after KodCode, none of these
changes is clear. The bounded versions are more expensive
there at equal attempts. Giving the price-only learner
50% more attempts covers both solver and full costs for
relations. The change is 84.51% to 85.07% [0.00, 1.75].
For standard at 16× the first covering budget gives the
control 25% extra and the change is 83.94% to 84.79%
[−0.50, 2.49]. Standard at 4× needs the 50% increment and
moves 84.23% to 84.51% [−1.27, 2.03]. No change on 4+.

Independent replay agrees throughout. A shell interruption
stopped the original fit for the other-source test. The
partial snapshot remains in `interrupted-brx/` and was
excluded. Reran the complete fit and remaining cells under
the same limits. Evidence in `launch/{bounded-clock.sh,bounded-holdouts.sh,finish-bounded-holdouts.sh,bounded-coverage.sh,budgetx.py}`,
`b{r,s}*-checks.json`, `b{r,s}-grouped.json`, `bc-read.json`
and `audit-{bm,br*,bs*}.json` in the same directory.

## Transfer after changing the action set during training

The larger table now has a positive interval at 50k with
both encoders on the excluded groups. Evaluate the **live**
learner frozen at the last scheduled update, using its own
first answers throughout, even if its stream score is worse.
Both models start with equal prices. Use the larger table
with early activation for both representations. Compare
to the same schedule learning prices only and to the fixed
given prior. Use the predeclared shuffle 0 for a pilot,
then the other orders as a check if positive. No dev tuning
and no locked test.

Primary is dev at 20 ms and 50k attempts with the same
lifted delayed engine. Alternate clock order. Secondary
is 50k alone. Report the impact of the initial stream
separately from deployment. Look for positive paired source
intervals and a positive 4+ change against the corresponding
learner. Compare solver CPU and wall, then full evaluation
CPU and elapsed, charging inference to both. A deployment
claim needs both solver clocks covered. Require the full
clocks including training for a cold claim. If the intervals
overlap zero, describe how much of the gain over given
prices survives instead of crediting the new functions.

## Changing the action set during learning

**A bounded dictionary helps on first encounters.** The
[learner](../experiments/traced_fragments/library.py)
starts with equal non-read prices, takes the first program
matching the examples and gets no grades. After each
[doubling](traced-stream-statistics.md#earlier-updates-help-from-an-equal-start),
it can change both the prices and the executable actions.
The [estimator](../experiments/search_prices.py) prices new
functions from their feature sums. Old and new actions
share the covariance of questions weighted by base action
counts. New patterns can overlap and do not get extra
votes in the covariance. The learner discards each path
after updating. Search, stream grouping and the audit logs
remain outside the memory bound.

| Stream at 50k, initial prices equal | Solved | 4+ | Wrong given a submission | CPU (s) | Elapsed (s) |
|---|---:|---:|---:|---:|---:|
| Standard, prices only | 70.73% | 54.12% | 21.23% | 123.92 | 28.38 |
| Standard, 4× | 71.33% | 54.68% | 20.65% | 122.93 | 28.25 |
| Standard, 4× delayed | 71.34% | 54.96% | 20.56% | 123.24 | 28.15 |
| Standard, 16× | 71.28% | 54.68% | 20.49% | 123.04 | 28.18 |
| Relations, prices only | 70.11% | 52.72% | 21.52% | 123.55 | 28.34 |
| Relations, 16× | **71.20%** | **54.07%** | **20.45%** | **119.88** | **27.73** |

The table size is relative to the library limit. Prices-only
means the same learner has no candidate table. The first
order passed the screen with +0.88 and +0.63 points for
standard at 4× and 16× and +0.78 with relations. Mean
changes below pair the same source across all orders.

* Relations gain +1.09 points [0.56, 1.63] over prices alone,
  +1.36 [0.33, 2.43] on 4+ and +1.67 [0.87, 2.49] in the
  second half. Both total CPU and elapsed fell (2.97% and
  2.14%). At 16× the complete table takes 1.819 MiB of
  numerical statistics, excluding the pattern keys,
  Python objects and current policy.
* Standard gains +0.60 [0.15, 1.06] at 4× and +0.55
  [0.03, 1.09] at 16×. Timing savings are below 1% on
  both clocks. The positive 4+ point estimates are
  uncertain. Activating functions immediately instead of
  waiting for evidence equal to the table capacity at 4×
  changes the second half by −0.13 [−0.61, 0.35]. The
  prediction of extra value from earlier access failed.
  At 16× the delayed condition coincides with prices alone
  since no scheduled update reaches that threshold.
* Against the earlier given table with 100% extra attempts,
  relations improve 69.80% to 71.20%, +1.40 [0.15, 2.63]
  at 11.39% less total CPU and 4.65% less elapsed. Standard
  at 16× improves to 71.28%, +1.48 [0.24, 2.71] while
  saving 9.05% and 3.10%. With equal prices held fixed at
  50k the control reaches 62.93%. The complete learner with
  relations gains +8.26 [6.85, 9.67] with 31.03% less CPU
  and 18.85% less elapsed. These fixed controls use the
  earlier timings on this host.

All nonempty candidate tables reached capacity and evicted
patterns. At 16× the solver used a learned call in 25.29%
to 28.36% of submissions across representations and orders.
Every checked expansion ran correctly on the shown inputs.
Every training digest, learned definition, stage and parameter
check matched the reconstructed prefix. All grades agreed on
independent replay. See `launch/{grow-while-solving.sh,grow-more-orders.sh,evolving.py,evolveproof.py,pool-bo-orders.sh}`,
`bo*-proof.json`, `bo0-summary.json`, `bo-orders.json` and
`audit-bo*.json`.

## Frozen snapshots from the evolving learner

**The online gain over prices alone is uncertain on dev.**
Freeze the last policy used in each stream. The 20 ms pilot
on the initial order gives 57.58% for standard prices and
57.17% with a library. With relations the corresponding
scores are 55.42% and 55.33%. At 50k without a clock,
standard improved 63.50% to 64.50% using 9.93% less solver
CPU, motivating the additional orders. The across-order
averages, including the original, follow.

| Frozen solver on dev | 20 ms | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Given, fixed | 50.36% | 21.83% | 59.50% | 34.67% |
| Standard, prices | 56.89% | 31.33% | 62.39% | 37.11% |
| Standard, prices and functions | 57.17% | 30.17% | 63.39% | 38.33% |
| Relations, prices | 54.64% | 27.94% | 61.56% | 37.11% |
| Relations, prices and functions | 55.31% | 28.44% | 61.72% | 36.56% |

At 20 ms adding the library changes standard by +0.28
points [−0.99, 1.60] and relations by +0.67 [−0.41, 1.80].
The solver cost differences are below 1%. At 50k the
changes are +1.00 [−0.12, 2.25] and +0.17 [−1.00, 1.34]
with 1.96% and 2.34% less solver CPU. Adding the entire
training stream to the evaluation cost for these 50k
comparisons gives 1.12% lower CPU and 0.95% lower elapsed
for standard, 2.76% and 2.04% lower for relations.

Compared to the given fixed table, standard with functions
gains +6.81 [4.60, 9.15] at 20 ms using 9.70% less solver
CPU and 9.64% less solver wall. Relations gain +4.94
[2.81, 7.22] with 7.71% and 8.03% less. The complete
evaluation jobs cost 13.57% and 11.64% more CPU respectively,
even before training. At 50k, clock removed, standard uses
34.25% more solver CPU than fixed and relations 28.94%
more. No cold saving over fixed from these dev comparisons.
Use the [matched long-budget result](traced-counterexample-teacher.md#training-and-one-dev-pass)
for that question. All grades agreed on replay and late
responses received no credit. No locked test.

See [figure](../reports/traced-open-search-20261220/growth.png),
`launch/{bounded-dev.sh,bounded-dev-repeats.sh,plot-growth.py}`,
`bd-summary.json`, `bd-combined.json` and
`audit-{bd,bdall}.json`.

## Reproducing the implementation

Use [the guide](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)
with `--stream-ridge --stream-doubling --stream-grow 96 1536`.
The [maintained implementation](../experiments/traced_fragments/stream.py)
reproduces 100% of the order 0 programs, attempt and
execution counts, prefix digests, definitions and grades.
The final parameters match bit for bit. This holds at
both table sizes for standard and 16× for relations.
All new answers replayed. See
`launch/{verify-bounded-port.sh,bounded-verify.py}`,
`be-proof.json`, `audit-be.json` and `be-*.npz`.

## Does the small learner transfer with a longer search?

The [cold comparison](traced-counterexample-teacher.md#training-and-one-dev-pass)
showed that functions were more valuable to a longer search.
Test if this also holds when the learner discarded each answer
after updating its statistics and received no grades. Freeze
the same final snapshots as above, without any extra fit.
Use the same delayed solver, indexed list decomposition, 10%
joins and 1M cap for all snapshots. Keep each training order
and each start identical within a pair.

* Compare prices alone and the 16× table. Standard task
  features are primary for dev. Also check anonymous relations.
  Predict a positive 4+ change and at least a point overall
  for standard. Require a positive paired interval by source
  across orders and no higher CPU or elapsed to claim progress
  at fixed cost. Inspect the change outside replay of the
  fixed verified archive. That archive differs from each
  ungraded stream.
* Charge the whole originating stream, even its tail after
  the last update, to one pass through dev. Compare to the
  original verified learner at 1M and the fixed control at
  2M, and only use the registered next controls (1.5M learned,
  2.5M fixed) where needed to cover cost. Compare medians of
  complete jobs and also show means if they differ in direction.
  Treat the earlier block of measurements as historical.
  Keep these comparisons separate from the paired contribution
  of growing the library. No further adjustment on dev. No
  locked test.

### A replay control for the evolving dictionaries

Add a stricter transfer check before running the long
comparison. Exclude any question solved in full by any
submission of any of the compared learning streams,
including incorrect submissions and the tail after the
last fit. Use the union across all orders, prices only
and 16×, standard and relations. Score the same questions
in each comparison. This archive is diagnostic only and
unavailable to the learner. Test the long-budget change
with functions and the primary frozen learner against
fixed prices. Look for a positive interval outside
whole-answer replay. No new training or adjustments.

## Using the final batch at deployment

An online snapshot must predict its last batch without
seeing that batch's answers. The [doubling rule](traced-stream-statistics.md)
can leave a large gap between that snapshot and the state
ready for the next request. In the stream logs, the final
batch contains 43.85% to 46.28% of submissions across
orders and representations. Its statistics have already
been accumulated by the time the learner stops. The policy
saved for the previous comparisons never used them.

**Prediction.** Estimating prices and choosing the dictionary
once more at export can raise the solve rate of a frozen
solver. Start from the same initial conditions, learn only
from completed training requests, keep all ungraded answers
eligible and preserve the exact online trajectories. No
extra search for a label and no reparse of an old solution.
Check all submitted programs, attempts and grades against
the original streams. Independently reconstruct the
accumulators for the final update, including expansion
under the definitions in effect at submission. The final
model must never solve the stream it learned from.

Use the 16× dictionary and prices only, same capacities,
shuffles and representations. The standard features remain
primary. Compare the new and old snapshots at 1M attempts
on dev with the same engine. Compare prices alone with
functions, and compare to fixed search and the earlier
price learner at the same covering budgets as above.
Use the same union of submissions to exclude whole-program
replay. Charge the original stream to the old model and
a fresh complete stream with export to the new model.
A saving of 10% with no accuracy loss or a gain of at
least one point over the last active snapshot with a
positive interval, positive 4+ change and no extra CPU or
elapsed would favor a general change of export policy.
Report the comparisons to the other search methods even
if the export rule is inconclusive. No changes based on
dev outcomes, no test. This is an additional deployment
check motivated by the schedule, after seeing some of
the old snapshots on dev.

## Transfer of the last active policy at 1M

**The online advantage of the dictionary is uncertain on
dev, even with more search.** Both representations gain
0.89 points over their own price learners. The standard
features give a paired interval of [−0.29, 2.15], with
+0.33 [−1.55, 2.23] on 4+. For relations the corresponding
interval is [−0.23, 2.01] and the 4+ change +0.89 [−1.09,
2.79]. Below, CPU and elapsed include the **entire**
training stream plus one dev pass, summed within order
before taking medians. Rates average over orders. Each
dev model is the last active policy in its online run.

| Features and learner | Solved | 4+ | Beyond own archives | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|
| Standard prices | 66.72% | 43.67% | 55.56% | 612.05 | 94.58 |
| Standard with functions | 67.61% | 44.00% | 56.49% | 625.65 | 96.46 |
| Relations prices | 66.06% | 43.67% | 54.85% | 631.09 | 97.98 |
| Relations with functions | 66.94% | 44.56% | 55.63% | 608.35 | 94.52 |
| Earlier verified prices at 1.5M | 66.50% | 41.67% | 54.93% | 759.33 | 111.06 |
| Fixed at 2.5M | 66.00% | 42.33% | 54.93% | 831.09 | 110.62 |

Relative to their own price learners, functions cost
2.22% more CPU and 1.98% more elapsed for standard, 3.60%
and 3.53% less for relations. The same signs hold for
means. At 1M the earlier verified price learner is cheaper
on both clocks. Fixed at 2M covers only CPU. Against
the covering historical controls shown in the table,
standard with functions gains +1.11 [−0.61, 2.85] and
+1.61 [−0.34, 3.56] respectively. This is weaker evidence
of transfer than the [verified library](traced-counterexample-teacher.md#training-and-one-dev-pass).

Replaying the entire union of submitted programs solves
29.00% of dev. On the rest, standard with functions gains
+0.94 [−0.61, 2.59] over its own prices and +1.56
[−0.96, 4.15] over the fixed 2.5M control. For the separate
diagnostic excluding the earlier verified archive, standard
improves 57.15% → 58.05% and relations 56.40% → 57.30%.
All replay outcomes were definite. All graded outputs and
budgets checked. See
`launch/{long-bounded-dev.sh,bounded-longcost.py,check-bounded-replay.sh,blarchive.py}`,
`bl-{summary,cost,novel}.json`, `audit-bl.json` and
`audit-bl-union.json` in the campaign folder.

## Export after learning from every submission

**The learner using only shape and equality benefits from
a library on dev at the same attempt ceiling and lower
measured cost.** At 1M the gain over its own price learner
is +1.44 points [0.11, 2.79] with 2.47% less CPU and 1.34%
less elapsed, including the whole stream. Means also drop
3.08% and 3.13%. On 4+ the estimate is +2.11 [−0.11,
4.43]. Outside the union of all their submitted programs
it gains +1.80 [0.09, 3.59]. Intervals are paired by
generating program across shuffles. This is a secondary
comparison, with small timing margins and no adjustment
for multiple comparisons.

| Final update, 1M | Dev | 4+ | Outside replay | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|
| Standard prices | 66.56% | 43.44% | 55.40% | 580.07 | 89.59 |
| Standard with functions | 68.11% | 44.89% | 56.96% | 619.67 | 97.23 |
| Relations prices | 66.28% | 43.22% | 54.77% | 599.37 | 92.59 |
| Relations with functions | 67.72% | 45.33% | 56.57% | 584.56 | 91.35 |

For standard features, the **primary** comparison, functions
gain +1.56 [0.28, 2.89] but cost 6.83% more CPU and 8.53%
more elapsed (means +2.35% and +2.69%). These comparisons
hold the starting prices and learning rule fixed. Introducing
functions can also change what the learner submits and
trains on. Standard with functions vs the historical
controls at 1.5M learned and 2.5M fixed gains +1.61
[−0.21, 3.50] and +2.11 [−0.18, 4.42] respectively.

**The effect of one more update itself is uncertain.**
Relative to freezing the last policy used in the stream,
the change is +0.50 [−0.51, 1.51] for standard with functions
and +0.78 [−0.11, 1.69] with relations. For standard this
uses 0.96% less CPU but 0.80% more elapsed (means 6.07%
and 5.05% less). Prices alone change −0.17 and +0.22
points. Leave the default alone. Use
[`--stream-final`](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)
to export after the final observation. The new library
retains 79.86% of previous patterns with standard features
and 78.12% with relations. All submissions, grades, attempts
and update prefixes agree with the previous streams.
Independently expanding the answers and tracking candidates
reproduces the final parameters bit for bit.

See `launch/{final-training.sh,final-proof.py,final-dev-pass.sh,final-cost.py}`,
`fe*-*.npz`, `fe-proof.json`, `fd-{summary,cost}.json`,
`audit-{fe,fd}.json` and `audit-bl-union.json`.

### Control for VM calls as well as clocks

The dictionaries change which programs are tried.
Despite lower time, the relations learner executes 4.12%
to 14.32% more VM calls on dev across the orders. These
are uncached [word evaluations](../experiments/traced_fragments/search.cpp),
a different unit from primitive instructions or candidate
attempts. Standard also takes longer. Give each **price-only**
control 25% more attempts. If the median total CPU, elapsed,
attempts or VM calls across training and dev fail to cover
the library, try 50% then 100% extra attempts. Use the same
frozen exports, grading, and own-archive check. Retain both
feature sets. I expect the gain to narrow. Require a positive
paired interval with positive 4+ and both budgets covered
before claiming an advantage robust to the accounting
choice. No adjustments to the learner.

## Functions against a more expensive price learner

**The standard learner passes the covered-cost comparison.**
At 1M attempts, adding functions to its actions beats the
price learner at 1.25M by 1.44 percentage points [0.12, 2.81].
The gain with shape and equality features is smaller and
uncertain at this budget. Both save CPU and elapsed time
even when paying for all training on a single dev pass.
Both also try fewer candidates and make fewer VM calls.
The first extra budget covered all costs. No further
budget increase was needed.

![Whole job and dev accuracy](../reports/traced-open-search-20261220/export.png)

| Inputs | Prices only | Add functions | 4+ | Outside replay | Attempts | VM calls | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard | 66.67% | 68.11% | 43.67% → 44.89% | 55.56% → 56.96% | −15.74% | −11.69% | −10.24% | −7.39% |
| Shape and equality | 66.61% | 67.72% | 43.89% → 45.33% | 55.24% → 56.57% | −15.44% | −10.77% | −17.89% | −15.07% |

The latter gain of 1.11 points spans [−0.23, 2.48].
The 4+ and replay exclusions are directionally consistent
but all of their paired intervals include zero. The replay
check excludes solutions in the union of whole training
submissions across compared learners and orders. The
comparison changes the action set **during learning**
as well as during evaluation. Different discoveries can
change the data that subsequent estimates use.

All costs compare medians over orders, including learning
from the shuffled training stream, startup, search and
grading, with the engine prebuilt. Mean CPU and elapsed
also fall (standard 13.76% and 11.63%, relations 17.32%
and 15.46%). All submitted programs regrade identically.
This is a follow-up on the same dev split, with unadjusted
95% paired source intervals. Keep the fixed-price and
equal-attempt comparisons alongside it.

See `launch/{cover-work-fc.sh,total-work.py,plot-export.py}`,
`fc-{summary,cost}.json` and `audit-fc.json` alongside the
export artifacts above.
