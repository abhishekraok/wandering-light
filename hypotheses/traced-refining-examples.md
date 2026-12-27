# Can the solver learn which distinctions to make on demand?

## Before refining example sets, 2026-12-25 Pacific

**A small observation can be enough until a counterexample
proves otherwise.** Every shown example separates programs
that could otherwise share a single value in the chart. On
the other hand, many programs can already be distinguished
or eliminated on the cheapest observations. Start a problem
using a coarse equivalence. If an answer fails an unused
shown example, make that example part of the definition of
equivalence and try again. Learn which examples are useful
from the disagreements. This follows the general idea of
[abstraction refinement](https://arxiv.org/abs/1710.07740).
Here there is no abstract interpreter or additional oracle.
A request supplies all the observations.

[Choosing a fixed subset](traced-open-search.md#selection-on-traced-dev)
saved time against an eager solver. Training a selector cost
more than one deployment saved. The current solver already
delays evaluation and includes [backward steps](traced-learning-without-requests.md).
Most proposals only see the cheapest example during a screen.
For a win we need to save on the remaining work without
merging away too many useful programs.

* Use the corrected student on tune, 10% handwritten joins,
  lifted words, delayed evaluation and caching. Keep prices
  based on the complete request constant throughout. Use the
  shortest two or three pairs by combined serialized size.
  Compare with preferring distinct outputs, taking the original
  order, and using long pairs first. Include one or four
  active pairs as extremes. Test at 10k and 50k. Verify **all**
  other shown pairs before returning. A rejected fit can trigger
  a restart with just the failed pair added, a restart on every
  pair, or abstention as a diagnostic. Count every restart and
  extra replay against the same budget. Run ordinary independent
  grading. No hidden examples or task metadata enter search.
* Record rejections, repairs, changes to the search at 4+ steps,
  and both CPU and elapsed. Check all-pairs parity on stock
  search. Expect that growing the subset helps most on longer
  programs. A miss can have lost a useful intermediate through
  a collision without ever getting a chance to refine it.
* If a subset can save 15% of solver CPU with at most two points
  lost, learn to choose the observations from **existing** paid
  training trajectories. Replay the successful intermediate
  expressions on the shown pairs. Estimate which examples
  distinguish an intermediate from other available values or
  expose failed fits and how much they cost. Start with a
  linear rule. Distinguish the effect of the learned order from
  the effect of refinement. Charge the extra fitting and replay.
* Require at least 10% less solver CPU at equal or better
  solve rate with both whole-job clocks reduced, or an extra
  point with positive 4+ and at most half a point lost at the
  other cap. Confirm on excluded training source groups after
  refitting there. Give the cheaper solver additional attempts
  in steps of 25%, 50% and 100%, then double until covering
  both median costs, including training. Only a positive
  paired result warrants registering a dev test.

Evidence in the main checkout under
`checkpoints/learning-value-20261221/`. No locked test.

## The last check needs a budget, 2026-12-25 Pacific

The first implementation gave an active subset every
remaining attempt. A successful backward step could then
leave **no work to verify a candidate**, forcing an
abstention. At 10k with four short pairs preferring diverse
outputs, 11.34% of all requests ended with a proposed join
and no remaining verification allowance. This rate is
9.97% at 50k. Those candidates may be wrong.

| Start and response to a failure | 10k | Solver CPU | 50k | Solver CPU |
|---|---:|---:|---:|---:|
| Full solver | 71.48% | reference | 73.88% | reference |
| Shortest two, add the failed pair | 64.95% | −19.5% | 70.10% | −28.9% |
| Shortest two, restart on all | 69.76% | +0.1% | 73.54% | −10.9% |
| Diverse three, restart on all | 67.01% | −15.9% | 72.51% | −16.4% |
| Diverse four, add the failed pair | 64.95% | −20.3% | 70.10% | −19.7% |

The diverse triple clears the preliminary speed threshold
at 50k. Before learning a selector, repeat the screen with
one attempt held back per omitted pair on each restart.
Debit only actual checks. This still uses the original
total attempt cap and the same ordinary scoring. The
disabled wrapper matches all programs, work and grades.
See `launch/{refine.py,refine-src/replay.cpp,refine-examples-rf.sh}`,
`rf{10,50}-proof.json` and `audit-rf{10,50}.json`.

## Reserving verification work, 2026-12-25 Pacific

**Starting with four pairs and adding a failed example
recovers 5.84 points at 10k** over the earlier implementation.
It is now within 0.69 points of full search. No subset rule
clears the final target. Restarting on every shown pair
remains competitive even if the first attempt often fails.

| Initial choice | Response | Rejected at 50k | Solved on restart at 50k | 10k | Solver CPU | 50k | Solver CPU |
|---|---|---:|---:|---:|---:|---:|---:|
| All | None | — | — | 71.48% | same | 73.88% | same |
| Shortest two | All | 65.64% | 45.02% | 70.79% | −3.7% | 73.88% | −9.4% |
| Longest three | All | 25.09% | 14.78% | 70.45% | −10.7% | 73.20% | −16.8% |
| Diverse three | All | 36.77% | 21.65% | 69.42% | −10.1% | 73.54% | −16.3% |
| Diverse four | Add failure | 21.31% | 8.93% | 70.79% | −13.7% | 72.85% | −18.2% |

Rejections and successes after a restart are shares
of all requests. Rejections include a candidate that
cannot be executed safely. At 50k this affected 0.69%
of all requests with the diverse triple. That variant
saves 11.2% job CPU and 4.8% elapsed, and loses 0.34
points. Starting with the shortest two matches the
score, but costs 1.3% more elapsed. Disabling the
wrapper still reproduces every answer and attempt.
All returned fits agree with independent grading. See
`launch/{refinereserve.py,refine-reserve-rg.sh,refstat.py}`,
`rg-flow.json`, `rg{10,50}-proof.json` and
`audit-rg{10,50}.json`.

### Before choosing the examples by learning

Use two sources of evidence in the training challenges,
both available before adding new computation. A verified
path identifies intermediate values that must survive
merging. Give credit to examples that separate each from
other available values, including rejected subexpressions.
Separately form panels of extra **training** pairs that the
challenger already queried up through its recorded witness.
Learn which pairs exposed a wrong program. Using the
original shown pairs for this second target alone would
be uninformative because all rejected programs passed them.
Use no pair after the witness for that rejection.

Fit ridge on within-request differences. Rank by either
target or their average, with 0.25 standard deviations
of penalty per unit of standardized log size and a 0.5
penalty for a repeated output. Test two and three pairs
with full restarts, four with incremental restarts, and
the blended triple without either penalty separately
or together. Compare to shuffled targets within each
panel and the original rules. The selector sees only
shown pairs. Include fitting, loading, and extra
verification in the cost comparison. Keep the original
promotion criteria.

## A learned selector saves search time at 50k but misses on total cost

**Only the larger budget is close.** At 10k every
learned selector with its actual labels loses solves.
At 50k the failure rule and the blend with the
intermediate-value rule tie ordinary search. Each
starts with four visible examples and adds a failed
check on restart. The other learned rules lose.

| Selection at 50k | Solves | 4+ | Solver CPU | Job CPU | Job elapsed |
|---|---:|---:|---:|---:|---:|
| All examples | 73.88% | 64.60% | — | — | — |
| Fixed diverse | 72.85% | 62.83% | −20.93% | −13.21% | −7.71% |
| Failures | 73.88% | 64.60% | −11.56% | −7.64% | −3.65% |
| Failures shuffled | 72.85% | 61.95% | −17.66% | −9.80% | −2.12% |
| Blend | 73.88% | 64.60% | −13.14% | −9.78% | −3.33% |
| Blend shuffled | 73.54% | 63.72% | −17.78% | −12.04% | −6.79% |

The true blend restarts on 11.68% of requests against
17.18% after shuffling. Starting with two raises that
to 40.55%. Checks and restarts count against the
attempt cap. Replayed all submitted programs.
The table covers deployment, including loading and
grading. After paying for fitting too, elapsed rises
36.74% for failures and 37.06% for the blend.
Neither passes the full-cost screen in this order.

See `launch/{teaching-te.sh,teach_examples.py,relearn.py,refstat.py}`,
`te-index.npz`, `te-index.monotonic.json`,
`te{10,50}-proof.json`, `te-flow.json` and
`audit-te{10,50}.json`. 2026-12-26 Pacific.

### Before checking the effect of paying for the fit

At 50k repeat both ties in rotated order and include
the original timing in the median. Rerun fitting too.
Give the original solver 25%, 50% and 100% extra search
and double until both job clocks cover the fit plus
deployment. No added grade or training data. Expect the
ties to disappear. Report the break-even workload at
equal caps if both deployment clocks improve. Keep the
original promotion rule. Evidence prefix `ter`.

## Charging the chooser against more search

At 50k, solving on examples chosen using previous
failures still ties ordinary search at **73.88%**
on tune. The first ordinary limit covering both median
bills after fitting is 200k, reaching **75.95%**, with
69.91% vs 64.60% on 4+. The large jump to coverage
reflects the time to fit, and a coarse ladder.
Even 62.5k reaches 74.57%, but does not cover
elapsed time. Stop at tune.

| Chooser | Solver CPU | Deployment CPU | Deployment elapsed | With fit, CPU | With fit, elapsed |
|---|---:|---:|---:|---:|---:|
| Failures | −9.49% | −4.85% | −0.85% | +2.22% | +41.44% |
| Blend | −10.16% | −7.74% | −3.29% | −0.66% | +39.22% |

Relative to the same 50k ordinary deployment.
Extrapolating the separate median times, fitting the
blend breaks even on both clocks after about 13
deployments. Failures alone take about 50. This
projection is sensitive to small timing differences.
Rechecked fit, programs, grades and work in the
original and rotated timings. See `launch/tercost.py`,
`pay-chooser-ter.log`, `ter-results.json` and
`audit-ter*.json` in the same directory. 2026-12-26
Pacific.

## Before computing an individual value only when needed

Can search defer work without collapsing distinct
computations? The [earlier restart](#before-refining-example-sets-2026-12-25-pacific)
used a subset of examples for the entire search until
a solution failed. The [recent profile](traced-optimizing-inventions.md#little-work-can-be-avoided-by-rejecting-the-first-example)
suggests that many costly calls come **after** the
first check. Try [call by need](https://launchbury.blog/wp-content/uploads/2019/01/semantics-of-lazy-evaluation.pdf)
inside search. A value on an example has a recipe.
Compute it when a downstream operation needs it or
when two answers to the same question look identical
so far. Remember it from then on.

* Use the 25k ungraded learner with the current 100k
  deployment setup on training tune. Use the discovered
  inverses, function cache, shortest pairs first and
  10% reserved for backward steps. Keep the ordinary
  first check of a direct answer. At promotion into
  the chart, use the first two examples, and extend
  if needed to distinguish a computation from a constant.
  Test starting with three and four as well. A hash
  match alone can never establish equality. Resolve
  collisions on demand. Verify on **every** shown pair
  before returning a candidate. Regrade independently.
* This is still a change to search. A program can be
  valid on an early pair and undefined on an example
  we have yet to see. It might generate useless work
  before we discover that. Compare to the unmodified
  solver and the same new implementation with full
  initial evaluation, which must reproduce the earlier
  attempts and paths. As an ablation, try discarding
  candidates on a short match alone at two examples.
  Still check all final answers.
* Expect fewer executions. Interleave fresh processes
  for three rotations at 10k and 100k. Look for 8%
  less CPU and elapsed at 100k on the whole deployment
  with no score loss there and at most half a point
  lost at 10k. Also advance a gain of at least a point
  at the same cost, with improvement on 4+. Check
  smaller initial sets first. For qualification,
  compare with unmodified search given enough calls
  to cover both clocks. Report both clocks for the
  control implementation as well. Only the full
  equality method can support a claim that delayed
  evaluation preserves distinctions.
* Only then test on excluded training groups across
  orders. Charge practice too and check against more
  search, pairing by source. Require confirmed end-to-end
  savings or a positive lower bound on solves before
  considering integration. No dev or locked test.
  Prefix `ond` in `checkpoints/learning-value-20261221/`.
  2026-12-26 Pacific.

## Demand saves calls, coarse equality loses answers

At 100k, starting with three examples saved **8.51%
of actual executions**, 4.86% of CPU and 3.50% of
elapsed time. Every submitted program and grade
matched the original at both limits. Attempts changed
on 28.18% of requests at 100k. A delayed failure can
let an expression generate work before its invalid
operand is discovered. **Stop** before the excluded
groups. No option saved 8% on both clocks.

| Initial examples | Solve at 10k | Solve at 100k | 4+ at 100k | Executions | Job CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Original | 67.70% | 72.16% | 61.95% | — | — | — |
| All, new implementation | 67.70% | 72.16% | 61.95% | 0.00% | +0.42% | +2.12% |
| Two | 67.70% | 72.16% | 61.95% | −10.42% | +4.85% | +2.46% |
| Three | 67.70% | 72.16% | 61.95% | −8.51% | −4.86% | −3.50% |
| Four | 67.70% | 72.16% | 61.95% | −6.52% | −4.12% | −2.36% |
| Merge on first two | 55.67% | 62.20% | 47.79% | +31.50% | +8.40% | +1.96% |

Costs at 100k relative to original, median across
three rotations of the full deployment on training
tune. Starting with fewer examples increases the need
for recursive calls and collision checks. In the
three-example case, 0.52% of newly demanded values
failed. Merging on two examples loses nearly ten points
despite verifying final answers on every example.

The all-example control matched the original decisions,
search paths, attempts and executions. Independent
grades agree. See `launch/ond-src/`,
`launch/ondentry.py`, `launch/ondgrid.py`,
`demand-more-values.log`, `ond-tune.json` and
`audit-ond*.json`. 2026-12-26 Pacific.

## Before learning which example should veto a candidate first

The [continuation study](traced-learning-predictive-state.md#smaller-fixed-tables-compete-on-numbers-less-on-text)
shows how much a choice of examples can matter
for recovering a program. Return to the original
solver. The default [delayed evaluation](traced-open-search.md#delaying-execution-on-tune)
orders examples by the length of the serialized
input and output together. The **first** example
is special. Each proposal is executed on it,
and its result is used both for checking the
goal and for indexing proposals during backward
search.

Can a learner use a different first example to
make evaluation cheaper? A cheap input might
also be one where incorrect programs match
the target too often. An expensive one might
cause much unnecessary work in the reverse
index. Keep the full set of examples. Change
only the first, without changing the order
of the rest or the policy's inputs.

* Use the standard first 25k ungraded learner
  at 10k and 100k on training tune. Force each
  possible first observation exactly once per
  request in randomized order and repeat with
  new order and fresh process. Verify that
  ordinary ordering reproduces the same programs,
  attempts and executions as the earlier search.
  Grade programs separately after freezing.
* Report an optimistic saving from picking
  the best **CPU** observation per task on one
  repeat and measuring on the other, averaging
  both directions. Compare also minimizing
  actual calls and choosing the shortest input
  regardless of output. Report solve rates
  including 4+ and the rate at which order
  changes a submission. Check the upper bound
  on solves if we could pick the correct answer.
* Pursue if the optimistic saving in solver CPU
  reaches 10% or if the solve ceiling improves
  by one point or two points on 4+ at either
  budget. If so, train on practice or a
  separate deployment within training, keeping
  all tuning requests out of fitting. Charge a
  new predictor's training and runtime against
  longer search before claiming an improvement.
  Otherwise leave the first example alone.
  Prefix `orx`. 2026-12-27 Pacific.

## Choosing a different first example preserves every answer

Every choice made the same submissions and the
same solves. CPU fell by at most 9.93% overall
under the optimistic rule. This just misses the
screen at both limits. The 4+ subset had more
room on CPU, but no accuracy upside. Leave the
ordering alone.

| Search cap | Reference | Solve for every choice | CPU saved using timings | CPU saved minimizing calls | CPU saved by shortest input |
|---|---|---:|---:|---:|---:|
| 10k | All | 67.70% | 9.92% | 8.41% | 0.13% |
| 10k | 4+ | 51.33% | 11.48% | 10.67% | 0.22% |
| 100k | All | 72.16% | 9.93% | 8.13% | 0.08% |
| 100k | 4+ | 61.95% | 13.08% | 11.19% | 0.14% |

Timings select the cheapest example on one
repeat and charge its CPU on the other, pooling
both directions. Execution counts require trying
the options too. Minimizing calls saves 11.71%
of calls overall at 10k and 9.90% at 100k.
These are diagnostics on training tune. The
small difference from 10% could reflect timing
noise. Even these savings exclude fitting and
running any predictor. They apply only to the
solver, before adding shared costs.

The baseline matched the archived programs,
attempts and executions, and every choice
reproduced its decisions and work across
orders. See `launch/orx.py`, `launch/orcheck.py`,
`first-veto.log`, `orx-10000-0.json`,
`orx-10000-1.json`, `orx-100000-0.json`,
`orx-100000-1.json`, `orx-check.log` and
`orx-report.json`. 2026-12-27 Pacific.

## Before answering only the questions backward search asks

The learner [discovers backward steps](traced-synthesizing-inverses.md).
When a step asks for a missing argument, the solver
often needs to complete only a tiny part of the
[deferred search](traced-open-search.md#recovering-deferred-complements).
But asking for one result currently finishes many
programs agreeing on its first example alone. Can
the questions themselves organize an index of the
programs, refining classes only as they are used?

* After a forward miss, split the pending list for
  the first value by the answer to the next example
  **when requested**. Stop after splitting on that
  example, or continue on demand until the entire
  value is known. Use the new partitions on future
  requests. Still materialize entire known arguments
  when needed and check real answers on every shown
  pair. Unlike the earlier change to forward search,
  expect no loss of distinct results or reordering
  of proposals. Keep an eye on any differences due
  to when a duplicate enters the completed chart.
* Compare the current solver, an unmodified private
  copy and these two methods on training tune. Use
  the 25k ungraded practice model, lifted vocabulary,
  call caching and 10% synthesized joins. Use 10k
  and 100k attempts, three fresh executions in
  rotated order, warm binaries. Check programs,
  attempt charges, join decisions and independent
  grades. The amount of completed work can change.
  Record median execution counts, solver CPU,
  deployment CPU and elapsed, and peak memory.
* Primary split to full depth. Predict 10% lower
  solver CPU and 5% lower CPU and elapsed across
  deployment at 100k, no regression above 2% in
  either clock at 10k and unchanged solutions.
  Consider either if the comparison holds against
  both controls. Then try source-disjoint training
  groups including practice, and reinvest the
  savings. No dev or test. Prefix `kmj` in the
  previous directory. 2026-12-27 Pacific.

## Splitting on demand preserves decisions and saves execution

**Advance full refinement.** Distinguishing all
the answers a backward request actually needs
preserved every returned program and every
attempt and join charge on training tune. At
100k it saved 17.80% of search CPU, 12.36% of
deployment CPU and 12.01% of elapsed time.

| Attempts | How far to split as needed | Calls saved | Search CPU saved | CPU saved | Elapsed saved | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| 10k | Original | — | — | — | — | 56.0 |
| 10k | Through second example | 12.53% | 8.32% | 0.14% | −0.47% | 56.1 |
| 10k | As far as needed | 17.69% | 13.46% | 2.45% | 0.58% | 56.1 |
| 100k | Original | — | — | — | — | 114.3 |
| 100k | Through second example | 13.20% | 14.15% | 9.97% | 10.29% | 102.4 |
| 100k | As far as needed | 17.23% | 17.80% | 12.36% | 12.01% | 102.5 |

Solves were 67.70% and 72.16% at the two
budgets, 51.33% and 61.95% on 4+. Fresh
process medians across three rotations. The
private copy without changes agreed on programs,
attempts and executions. Against that copy, full
refinement saved 16.38% of search CPU and 11.57%
CPU and 12.01% elapsed on deployment at 100k.
Peak memory was almost the same as that copy.
Calls count uncached executions. The retained
chart was 31.93% smaller at 100k because fewer
unrequested alternatives had been completed.
No practice charged yet.

See `launch/kmjvariant.py`, `launch/kmjbuild.py`,
`launch/kmjentry.py`, `launch/kmjgrid.py`,
`ask-for-a-prefix.log` and `kmj-report.json`.
All submissions regraded separately. 2026-12-27
Pacific.

### Before spending the saved time

* Repeat the [ungraded 25k practice and 100k
  deployment](traced-practice-horizon.md#practice-without-any-solution-metadata-beats-longer-search)
  on source-disjoint training folds, in all three
  orders. Run ordinary search and full refinement
  in rotation during practice and deployment.
  Reuse the same charged preparation and backward
  discovery for each. Reconstruct every fit and
  audit grades after deployment. Check program and
  attempt parity at equal budgets including against
  the saved original answers. Report divergences.
* Against the original at 100k, take the last
  affordable **consecutive** cap on the grid 100k,
  110k, 120k, 125k, 135k, 150k, 175k, 200k. Sum
  folds and take the median over orders, both CPU
  and elapsed for the entire job including practice.
  Also show the last cap fitting every order. Stop
  at the first over budget. Make the choice by
  cost alone before reading scores. Report 95%
  intervals resampling sources with orders together,
  all requests and 4+, and show wrong answers.
* Expect identical decisions at equal attempts,
  at least 5% savings on both clocks and at least
  110k affordable. If so, make the improvement
  available as an option. Require a positive lower
  bound before claiming more solves and before
  proposing a frozen dev comparison. Measure the
  efficiency of this search method separately from
  any advantage of learning. Handwritten inverses
  can benefit from this organization too.
  Prefix `kmk`. 2026-12-27 Pacific.

## Deferred work pays for a longer search

![Same decisions with less work and the reinvestment](../reports/learning-value-20261221/paying-for-backward-requests.png)

**Spend the savings on 125k attempts.** On excluded
training sources the learner reaches **75.45%**
against **75.13%** when the original learner uses
100k. The gain is +0.32 points [0.16, 0.51] with
5.16% less CPU and 4.57% less elapsed time, including
learning. It is small but positive in every order.
The 4+ improvement is +0.42 [0.13, 0.78]. Wrong
answers also rise +0.16 [−0.02, 0.35]. The index
makes asking questions cheaper. The additional
solves require using the time it saves.

| Deployment | Solved | 4+ | Wrong | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|
| Original 100k | 75.13% | 60.11% | 17.65% | — | — |
| Refine 100k | 75.13% | 60.11% | 17.65% | 13.35% | 11.60% |
| Refine 110k | 75.24% | 60.25% | 17.70% | 9.39% | 7.91% |
| Refine 120k | 75.40% | 60.49% | 17.76% | 3.82% | 3.45% |
| Refine 125k | **75.45%** | **60.53%** | 17.81% | 5.16% | 4.57% |
| Refine 135k, over budget | 75.56% | 60.67% | 17.89% | −0.22% | 0.33% |

At 100k, **no change to any decision** in practice or
deployment. Keeping 25k practice saved 14.89% CPU
and 11.29% elapsed including discovery and preparing
the examples. Deployment alone saved 12.56% and
12.41% at equal limits. At 125k deployment alone
cost 1.89% more CPU and 1.72% more elapsed, so the
additional work draws on both savings.

All three orders fit at 125k. The 135k CPU miss was
close and the 120k job cost slightly more than 125k.
Treat these timings as measurements on one machine.
95% intervals resample source programs, keeping
orders together. They do not include timing error.
The baseline already had the learned functions
and backward steps. This comparison measures how
to execute those steps.

See `launch/kmkgrid.py`, `consuming-prefixes.log`,
`kmk-frozen.json` for the cost choice and
`kmk-report.json` for grades after independent replay.
Original submissions and decisions also agreed with
the earlier `arr` archive. 2026-12-27 Pacific.

### Before replay with the public option

Repeat the whole comparison with `--refine-joins`.
Freeze the 25k practice, 100k reference and
**125k** reinvestment from the cost rule above.
Check every decision, including on the larger
budget. Rebuild the models in each order and
exclude each generator group from practice in turn.
Compare actual CPU and elapsed again in rotation.
No selecting a new cap from the outcomes. If the
larger cap no longer fits, report it even if close.
The indexed variant and its private implementation
should also agree on work, including executions and
chart size, at identical limits. Reproduce evidence
of saved time on both clocks, and keep a positive
paired lower bound for a fixed-compute solve claim.

Separately check transfer to the handcrafted inverse
menu on tune. Use the same price predictor and words
as the earlier 100k tune check. Include the version
with no model at all and default prices, and with
learned inverses and the extra early check. Measure
ordinary and refined for each in alternating order
over three runs. Predict that savings depend on
backward lookup traffic. A change in attempted
proposals or returned programs at equal caps would
challenge the mechanism even if solves improve.
Prefixes `kmp`, `kmq`. 2026-12-27 Pacific.

## The public command also pays for 125k

Use `--refine-joins` in both phases. It reproduced
every private program, attempt charge, execution
count and chart size. The default still follows
the original ordering and execution strategy.
The [guide](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)
documents both the flag and its interaction
with the other options. Native entry point
`fragment_search_v8`.

At 100k the repeat saved 14.42% CPU and 12.28%
elapsed across the whole job. At **125k** the
full saving was **8.83% CPU and 7.47% elapsed**.
Even deployment on its own now saved 3.46% CPU
and 3.31% elapsed at 125k. Unlike the primary
run, this repeat could pay for the extra search
using deployment savings alone. Count on savings
for the whole job. They held in every order in
both measurements. Effect and intervals are
unchanged on the same requests.

The index keeps the answers already computed for
a candidate as a path through queues. A mismatch
stops work on that candidate and records its
result on that example. A later demand for that
prefix can continue from the next example. Visit
older, more deeply partitioned candidates first
to keep the original representative of an answer.
If the solver needs an argument independently,
it still computes the whole result. The [focused
tests](../tests/test_traced_fragment_refinement.py)
exercise exactly these interactions including a
failed early join. Caps and deadlines can still
affect parity.

See `launch/kmpgrid.py`, `public-prefix-search.log`,
`kmp-frozen.json` and `kmp-report.json`.
2026-12-27 Pacific.

### Frozen transfer to traced dev

Take the ungraded deployment with the original
**25k practice and 100k deployment** as the reference.
Try the public implementation, with 25k practice
and **125k deployment** fixed from the training
comparison. No changes on dev. Include the same
budget 100k to verify that refining has not changed
the original decisions. Repeat all three practice
orders for each, check the exclusion of dev by
generating program, reproduce the models from
submissions and audit grading separately. Check
the original programs and attempts at shared limits.
Keep the locked test closed.

* Primary is the change from the original to
  125k under the original complete job budget.
  Expect a small positive change with savings
  on CPU and elapsed time as above. Require
  both medians covered, 4+ improvement and
  the paired 95% interval by source above zero
  to claim a solve improvement. Show whether
  it fits every order and report wrong answers.
  If over budget, report the result at its cost.
  Time includes the common charges for preparing
  visible requests and discovering the backward
  steps wherever used.
* For interpretation give all comparison solvers
  the new index too. Give handcrafted search,
  equal prices with discovered inverses and
  learning prices alone sufficient work to cover
  125k refined search plus learning. First covering
  limit on **both** median clocks, plus sensitivity
  to covering each order. Use 125k, 150k, 175k,
  200k, 250k, 300k, 400k, 500k, 600k, 800k, 1M,
  1.5M and 2M as needed. Choose limits by cost
  before scoring the comparison. Use the same
  interval and 4+ rule for claims about each
  control. The comparison to prices alone
  concerns the contribution of learned functions.
* Compare accuracy at these budgets only.
  The earlier [verified learner](traced-counterexample-teacher.md#reinvesting-practice-savings-on-traced-dev)
  is a separate system with access to grades
  and a different compute allowance.

Prefix `kmr`. 2026-12-27 Pacific.

### Savings with different backward rules on tune

**The same change saves work even without a
learned policy.** At 100k on training tune the
untrained solver with handwritten joins used 8.72%
less CPU and 6.95% less elapsed time on deployment.
Refining still helps with learned prices, and also
when the backward search runs early. All programs,
attempt charges and independently checked grades
agreed at the same cap.

| Menu | Solved | Calls saved | Search CPU saved | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|
| Handwritten with fixed prices | 69.07% | 16.33% | 12.38% | 8.72% | 6.95% |
| Handwritten with learned prices and functions | 72.16% | 19.01% | 14.98% | 10.81% | 10.37% |
| Learned, with an early check | 70.79% | 18.57% | 19.30% | 12.58% | 13.68% |

These are deployment medians over three rotated
orders, including startup. The learned policy
was frozen. Comparing across rows would leave
out practice cost. See `launch/kmqgrid.py`,
`broader-prefix-search.log` and `kmq-report.json`.
2026-12-27 Pacific.

## Cheaper backward requests also transfer to dev

![Solve rates on traced dev including learning](../reports/learning-value-20261221/backward-requests-dev.png)

**Use 100k to preserve decisions or 125k to gain
0.44 points [0.11, 0.81] in solve rate.** With
ungraded practice on visible examples, the 125k
version saves 6.15% CPU and 6.03% elapsed against
the old 100k job. It fits every practice order.
The extra guesses are costly if a wrong answer
matters. Errors rise **1.06 points [0.48, 1.72]**.
If abstention is free, the measured break-even
error cost is 42.11% of the reward for a solve.

| Method and deployment limit | Solved | 4+ | Wrong | Gain with refined 125k (points) |
|---|---:|---:|---:|---:|
| Original 100k | 64.50% | 40.44% | 19.06% | +0.44 [0.11, 0.81] |
| Refined 100k | 64.50% | 40.44% | 19.06% | +0.44 [0.11, 0.81] |
| Refined 125k | **64.94%** | **40.89%** | 20.11% | — |
| Learn prices alone 125k | 63.06% | 38.44% | 22.06% | +1.89 [0.51, 3.32] |
| Handcrafted 400k | 63.50% | 39.00% | 22.83% | +1.44 [−1.05, 3.94] |
| Equal prices with learned inverses 250k | 59.00% | 35.33% | 24.17% | +5.94 [3.36, 8.64] |

Refining at **100k saves 15.51% CPU and 13.92%
elapsed** with identical decisions. No differences
in programs, billed attempts or grades wherever
the archived runs overlap. Spending part of that
saving on 125k improves 4+ by 0.44 points [0.00,
1.03] with the lower endpoint touching zero. The
overall changes across orders are +0.50, +1.00
and −0.17 points. These are paired 95% intervals
over source programs, keeping orders together.
They exclude timing variability.

**Learning reusable functions alongside prices
helps.** Against prices alone, the 125k learner
improves in every order and on 4+ by 2.44 points
[0.36, 4.69]. Errors fall by 1.94 points [0.64,
3.31]. It saves 5.18% CPU and 3.94% elapsed at the
median. Against handcrafted search, a solve benefit
remains uncertain. Errors fall by 2.72 points [0.56,
4.87]. All controls also use the new index.

The table uses the first control budget covering
both median clocks. Requiring coverage within each
order gives prices alone 150k (63.11%, gain +1.83
[0.46, 3.25]) and handcrafted search 500k (63.33%,
+1.61 [−0.85, 4.10]). Equal prices stay at 250k.
Timing includes preparing the visible data and
discovering the backward rules where applicable,
25k practice where used and one deployment.
The verified solver has a different budget and
feedback. There is no comparison with it here.

See `launch/kmrgrid.py`, `transferring-the-index.log`,
`kmr-frozen.json` for the cost choices and
`kmr-verified.json` for rates and archive checks.
`audit-kmr0.json`, `audit-kmr1.json` and
`audit-kmr2.json` independently replay dev.
Training excludes dev by source program.
Locked test unused. 2026-12-27 Pacific.

### Does the same change help a verified solver?

A learner that uses feedback can afford a longer
deployment by making [one practice pass](traced-counterexample-teacher.md#repeated-timings-confirm-the-single-pass-at-50k).
It uses a different backward procedure, written
by hand. Does it also benefit from learning which
executions can be deferred? Here the index is
built online during each search. The trained
word prices and functions are unchanged.

* Start with that exact learner on excluded
  training sources. Refit on each complement,
  **100k practice**, 10% backward steps, lifted
  vocabulary, cache and delay. Use the original
  first verified programs, with and without
  `--refine-joins` throughout. Check practice,
  fitted weights, first submissions and attempts
  against the archive at the original deployment
  limit **400k**. Audit independently.
* Measure the cost of learning and deploying once
  with warm native code. Repeat in rotating order,
  sum across folds, take medians of complete bills
  on both CPU and elapsed. Try spending the
  savings on 500k, then 600k, 700k and 800k until
  the first exceeding either clock. If 500k costs
  too much try 450k. Choose by cost before grades.
  Report coverage by repetition as well. The
  reference here is the single verified pass itself,
  a tighter budget than corrected practice.
* Predict smaller savings than with learned
  backward steps. For a dev transfer require at
  least 0.20 points overall, positive 4+, and
  a positive lower paired 95% bound on excluded
  sources. A tie in solves with lower costs at
  equal limits still measures an efficiency gain.
  No locked test. Prefix `kvs`. 2026-12-27 Pacific.

## The verified pass gets cheaper too

![Both learners save time but only one benefits from more attempts](../reports/learning-value-20261221/same-decisions-different-savings.png)

**Keep the original 400k limit.** On training sources
excluded from learning, refinement preserves 77.30%
and saves **12.33% CPU and 11.28% elapsed**.
Every practice and deployment program, attempt
charge and grade agrees with the archive at equal
limits. Fitted prices and functions agree too.
Practice including fitting alone saved 6.97% CPU
and 4.71% elapsed. Deployment alone saved 16.87%
and 18.67%. This solver uses handwritten backward
rules. The earlier gain from spending the savings
on more attempts does not carry over.

| Deployment | Solved | 4+ | Wrong | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|
| Original 400k | 77.30% | 64.04% | 18.07% | — | — |
| Refined 400k | 77.30% | 64.04% | 18.07% | 12.33% | 11.28% |
| Refined 500k | 77.25% | 64.04% | 18.22% | 5.33% | 5.56% |
| Refined 600k, over budget | 77.40% | 64.04% | 18.36% | −2.46% | −1.09% |

500k fits in every timing repeat. Its solve change is
−0.05 points [−0.24, 0.10] and the 4+ change is
0.00 [−0.42, 0.42]. No new verified dev comparison.
See `launch/kvsgrid.py`, `verified-backward.log`,
`kvs-frozen.json` and `kvs-report.json`. Replayed
training and deployment independently. Intervals
pair by source program. 2026-12-27 Pacific.

### Can an earlier failed request reject a later one immediately?

The solver now defers most work on candidate inputs
until a backward step asks for them. The step still
computes its request on all examples if the first
answer looks possible. Can failed requests teach
the solver to stop generating later requests sooner?
This is a small test of [approximate membership](https://doi.org/10.1145/362686.362692)
as an index built while doing other work. Allow
false positives. A negative needs to be conclusive.

* For each observed first result, accumulate a bit
  mask of possible second results from complete
  operands. Add the second result for each pending
  operand when it first leaves its original queue,
  including any materialized by another query.
  Only after the queue is empty may an unset bit
  reject a new pair. Restrict this shortcut to
  synthesized backward rules with at least three
  examples. Keep charging for each proposal.
* On training tune use the frozen ungraded 25k
  policy, learned inverse rules, 10% backward
  search, lifting, caching and on-demand refinement.
  Compare production, an unchanged private copy,
  a 64-bit mask and a 256-bit mask on the second
  result. Use fresh processes, prebuilt executables,
  rotated trials, 10k and 100k. Require identical
  choices, attempts and independently replayed
  grades. Report executions, search CPU, job CPU,
  elapsed and peak memory.
* I expect modest savings at 100k. Advance only
  with at least 5% savings on search CPU and 3%
  each on both job clocks there over production,
  also beating the unmodified copy. Precedence
  for the smaller mask. No dev or test.
  Prefix `npd`. 2026-12-27 Pacific.

### An impossible pair saves few executions

Unchanged decisions and separate grades throughout.
The mask keeps the second result modulo its width
for first-result IDs below 4096. Above that it
leaves the question open. Completed columns and
the second evaluations of pending proposals both
contribute. The mask gave no consistent improvement
over the unmodified build.

| Proposals | Second result mask | Executions | Search CPU | Job CPU | Elapsed | Peak memory |
|---|---:|---:|---:|---:|---:|---:|
| 10k | Unmodified copy | 0.00% | −2.08% | +0.04% | −0.69% | +0.53% |
| 10k | 64 bits | −0.69% | −2.86% | +0.88% | −0.13% | +0.53% |
| 10k | 256 bits | −0.89% | −1.48% | +2.66% | +1.10% | +0.33% |
| 100k | Unmodified copy | 0.00% | −2.84% | −2.63% | −1.37% | +0.19% |
| 100k | 64 bits | −0.26% | −0.98% | −1.39% | −0.71% | +0.03% |
| 100k | 256 bits | −0.40% | −1.24% | −1.46% | −0.76% | +7.47% |

Median changes relative to production on training
tune. Stop here. See `launch/npdvariant.py`,
`launch/npdbuild.py`, `launch/npdentry.py`,
`launch/npdgrid.py`, `launch/screening-an-inverse.sh`,
`npd-report.json` and `screening-an-inverse.log`.
2026-12-27 Pacific.

## Before scheduling the first possible use of a value

The solver learns a price for each operation on the
current request. Can these predictions also determine
when an intermediate result needs to be evaluated?
[Early prediction of the final cost](traced-learning-completion-costs.md)
changed search order. Here we already know the kind
of the first actual result. We need a lower bound on
the cost of using it, and we have the learned prices.

Currently the solver takes a proposal of cost p and
finishes evaluating it on every example at p plus
the cheapest operation price in the entire language.
A cheap operation on numbers cannot use a list. Also,
a binary operation must pay for the *other* operand.
Until the first possible use, the solver can leave a
calculation pending. If it runs out of forward budget,
the existing backward index can ask only for values
it needs. The distinction from [deferring arbitrary
pairs](#demand-saves-calls-coarse-equality-loses-answers)
is that no partially tested value participates in
further forward search.

* Keep original prices, decisions,
  join budget and order within each kind. For a
  binary operation add a lower bound for the missing
  input, the minimum of a copy and the cheapest
  literal. First try this alone. Then keep a separate
  earliest use for each argument type, including
  both positions in a binary operation. If the
  bounds coincide use one pass. Check the whole
  answer after the first hit.
* Replay training tune at 10k and 100k under the
  ordinary 25k ungraded model in order zero,
  10% learned joins with refinement, lazy and cached
  evaluation. Compare production, an unchanged build,
  the binary adjustment and the typed adjustment.
  Rotate in fresh processes over three repetitions.
  Compare attempts, actions, programs, joins and
  independent grades. Inspect any difference. Report
  executions and retained intermediates separately.
  No claims about fixed-time deadlines.
* Look for at least 5% savings in solver CPU and 3%
  in both full-job clocks at 100k with no decision
  change, also improving on the private copy. Prefer
  the simpler adjustment if within a point. Then
  check the other practice orders at 125k and assess
  whether savings hold when learning is charged.
  No dev or test. Prefix `tla`, 2026-12-27 Pacific.

## The price of using a value predicts when to finish evaluating it

**Use both argument types and the cost of the
other operand in the next comparison.** Every
attempt, decision and grade reproduced. At 100k
this saved 20.11% of search CPU, 14.02% of job
CPU and 10.63% elapsed. The smaller search still
saved solver time but most job costs are fixed.

| Proposals | Delay from | Executions saved | Retained values saved | Search CPU saved | Job CPU saved | Elapsed saved |
|---|---|---:|---:|---:|---:|---:|
| 10k | Binary argument | 11.02% | 26.00% | 7.09% | 3.38% | 4.13% |
| 10k | Also by type | 16.33% | 39.37% | 13.26% | 3.79% | 4.15% |
| 100k | Binary argument | 12.92% | 26.92% | 12.18% | 8.75% | 5.90% |
| 100k | Also by type | 19.04% | 39.93% | 20.11% | 14.02% | 10.63% |

Median savings over production. The unmodified
copy saved 1.03% job CPU but took 1.12% longer
at 100k. Peak process memory fell 11.21% with
type and binary delay there. All tune solve rates
were 67.70% at 10k and 72.16% at 100k.
See `launch/tlavariant.py`, `launch/tlabuild.py`,
`launch/tlaentry.py`, `launch/tlagrid.py`,
`launch/first-use.sh`, `waiting-for-a-consumer.log`,
`first-use.log` and `tla-report.json`.
2026-12-27 Pacific.

### Before charging for practice and spending any time saved

Use all excluded training groups at 125k with
25k ungraded practice. Keep learned functions,
learned prices, 10% synthesized joins with
refinement and call caching. Use the chosen
schedule during both practice and deployment.
Repeat the ordinary solver on the same build
and verify it against the earlier results.
Use fresh processes with warmed binaries, include
setup, learning, search and grading, audit all
submissions separately. Require parity on attempts,
programs, grades and policy estimates at the same
budget. Report any disagreement, including changes to
which program represents an identical effect.

Predict at least 5% savings on both full-job
clocks at 125k. Try 150k and then increments
of 25k through 225k until either median exceeds
ordinary 125k. Select the last affordable cap
before considering grades. Report coverage by
order as well. To try a longer fixed search on
dev, require positive solve differences overall
and at 4+ with a positive lower bound overall,
pairing by source across orders. Check errors
separately. The method can still be useful at
equal attempts if longer searches do not pay.
No dev yet or locked test. Prefix `tlb`.
2026-12-27 Pacific.

## Waiting for a consumer pays for a longer search

**150k fits in every practice order.** With 25k
ungraded practice on the other training groups,
the increase from 125k gains 0.23 points [0.10, 0.37]
overall and 0.37 [0.09, 0.68] on 4+. The error rate
increases by 0.10 points [0.00, 0.21]. Changes and
intervals use unrounded rates and group by source
program. 175k missed the elapsed limit by 0.11%.

| Schedule | Solved | 4+ | Wrong | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|
| Common delay 125k | 75.45% | 60.53% | 17.81% | — | — |
| By type 125k | 75.45% | 60.53% | 17.81% | 10.84% | 8.70% |
| By type 150k | 75.68% | 60.91% | 17.91% | 5.92% | 4.28% |
| By type 175k, over | 75.81% | 61.19% | 17.96% | 0.62% | −0.11% |

With the limit held fixed, practice saved 9.59%
CPU and 6.71% elapsed. Deployment alone saved
11.11% and 10.17%. The model, attempts, programs,
decisions and grades agreed. The ordinary version
also reproduced the previous runs. Both used
refinement for backward calls. See `launch/tlbgrid.py`,
`spending-the-delay.log`, `tlb-frozen.json` and
`tlb-report.json`. 2026-12-27 Pacific.

### Before releasing the schedule in the shared command

Make the schedule opt-in with `--delay-by-type`.
Default to the previous delay. Restrict the new
one to lazy proposals with no timed join cutoff.
If a custom operation compares the generation order
of two different types to exploit commutativity,
fall back to the ordinary delay.

Repeat the comparison with the public command on
both sides. Require the same decisions as the
private version wherever the limits overlap.
Use the same stop at the first overrun and the
same criteria to consider dev. Require both
public and private comparisons to pass before
increasing the limit on dev. Frozen limits
will come from the public comparison. Compare
to unmodified scheduling in the same build and
report order sensitivity and errors. Prefix
`tld`. 2026-12-27 Pacific.

## The public implementation preserves the trained solver

The paired public runs reproduced the archived
programs and grades. Practice and deployment at
the original limits saved 10.87% of job CPU and
8.45% elapsed. At 150k the gains were 6.47% and
4.56%. At 175k the two clocks were
1.44% and 0.39% under budget. That narrow elapsed
margin had the opposite sign in the pilot. All
orders fit at 175k in this run. The solve gain
was 0.36 points [0.17, 0.57], to 75.81%.
A further increase to 200k overspent both limits.

See `launch/tldgrid.py`, `public-type-delays.log`,
`tld-frozen.json` and `tld-report.json`. This
comparison used the first public version. The
next check covers the final stopping condition.
2026-12-27 Pacific.

### Budget checks near the final price

Review identified an artificial case in the first
implementation. If a literal consumes the last
attempt, the old check at its first possible use
under the common delay may fire before the end of
the chart. Waiting for the new delay can miss the
check. The opposite can happen when the budget runs
out between these two boundaries. The distinction
is between `budget` and `exhausted` on a miss. It
can matter to callers.

Small menus reproduced both failures. Moving only
the check back to the ordinary boundary fixed both.
The affected solver tests passed. Rerun the full
public comparison, including the search for the
first overrun. Require the same programs, attempts
and grades at matching limits in both public runs,
along with the same savings and accuracy criteria.
Use the smaller of the two public caps if both
extend the previous limit. Prefix `tlq`.
2026-12-27 Pacific.

## Longer search still fits with the original stopping rule

![Price of first use and solve rate under the full job budget](../reports/learning-value-20261221/price-of-first-use.png)

**Keep 125k attempts for the same answers at
10.81% less CPU and 8.34% less elapsed.** For a
longer search, 150k fits in both public comparisons
and the pilot. Here it saves 6.15% CPU and 4.39%
elapsed. Every practice order fits. In contrast
175k missed the elapsed limit by 0.29% here.

| Public search | Solved | 4+ | Wrong | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|
| Common delay 125k | 75.45% | 60.53% | 17.81% | 163.35 | 26.33 |
| By type 125k | 75.45% | 60.53% | 17.81% | 145.69 | 24.14 |
| By type 150k | 75.68% | 60.91% | 17.91% | 153.30 | 25.18 |
| By type 175k, over | 75.81% | 61.19% | 17.96% | 161.78 | 26.41 |

The service completed the audit after the terminal
disconnected. The decisions reproduce at the same limits,
including comparisons with the initial public
code. The gained 0.23 points [0.10, 0.37] are
on the same held-out training sources as before.
Repeating the timings does not give additional
independent evidence about the solve rate.

See [the option](../docs/GUIDE.md#scheduling-forward-and-backward-work),
`launch/tlqgrid.py`, `checking-budget-stops.log`,
`tlq-frozen.json`, `tlq-report.json` and
`launch/plot-price-of-first-use.py`.
2026-12-27 Pacific.

### Before transferring the chosen deployment limit

Keep ungraded practice at 25k. Use the same
three orders on the complete practice split and
a fresh process per deployment on traced dev.
Use the public schedule in both phases. Retain
the 10% backward reserve and refinement, call
caching and lifted vocabulary. Reproduce common
delay at 125k and compare the chosen schedule at
125k and **150k**. Check that the 125k decision
and grade records match the archive. Audit every
submission. Keep the locked test closed.

* Primary comparison with 125k common delay.
  Predict identical answers for the same attempts,
  then higher solve at 150k with both clocks covered
  for the full job. Require a positive lower bound
  for an accuracy claim. Report order sensitivity,
  4+, and changes to incorrect submissions even
  if the budgets fail.
* Give the same improvement to all controls.
  Compare with learning prices without functions,
  fixed handwritten search, and uniform prices
  with learned backward rules. Start with 125k and
  150k, then use successive larger limits among
  150k, 175k, 200k, 250k, 300k, 400k, 500k, 600k,
  800k, 1M, 1.5M, 2M. Record the first limit
  covering both medians and the first covering
  both medians and every order before examining
  grades. Predict higher solves than prices alone,
  with a positive lower bound. Pair by source
  across orders. This is a frozen follow-up on
  familiar dev data. Prefix `tle`.
  2026-12-27 Pacific.

### Why do the learned prices save execution?

Does the speedup need prices that depend on the
particular request? A fixed price for every basic
operation makes the cheapest integer and list
consumers tie. The ordinary schedule is then
already tight. With a learned policy a single
cheap command might cause the ordinary schedule
to evaluate many values it cannot use.

* Freeze the ungraded fit `cpr0-25000.npz`, including
  the learned functions. Test four price policies
  on training tune at 100k. Use equal basic prices,
  the original manual basic prices, learned global
  frequencies, and full request-dependent pricing.
  Keep the learned word defaults in both fixed
  menus. In every case use the same lifted operations,
  inverse rules, 10% joins, refinement and call cache.
  Rotate paired schedules over three repetitions and
  audit answers. Compare attempts, decisions and VM
  executions within each policy. Report solver CPU
  and full deployment clocks separately. The same
  training is sunk for all.
* Predict no change to executions for equal basic
  prices. Expect at least 5 percentage points more
  execution savings with the full model than with
  either manual or global prices. Reconstruct the
  earliest permitted use of each type per request.
  Check that when neither delay increases, execution
  counts are unchanged. Group requests by the
  increase, weighting by the work of the original
  schedule. Policies also change which programs
  get tried. Compare savings within each policy,
  with no inference that a wider spread of prices
  is itself a good learning objective. Training
  only. Prefix `tlm`. 2026-12-27 Pacific.

## Type delays transfer to dev but more search barely changes solves

![Type delays save work with little gain from spending more on search](../reports/learning-value-20261221/delaying-work-dev.png)

**Use 125k with both delays.** This reproduced
64.94% on traced dev with the same programs, grades
and attempts. The full job saved 8.73% CPU and
6.87% elapsed, including 25k ungraded practice.
The frozen 150k limit fits every order but the
gain is uncertain, **+0.11 points [−0.11, 0.34]**,
with errors up **0.44 points [0.17, 0.76]**.

| Method | Solved | 4+ | Wrong | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|
| Common delay 125k | 64.94% | 40.89% | 20.11% | 85.72 | 12.94 |
| By type 125k | 64.94% | 40.89% | 20.11% | 78.24 | 12.05 |
| By type 150k | 65.06% | 41.00% | 20.56% | 84.27 | 12.83 |
| Learn prices alone 175k | 63.22% | 38.56% | 22.61% | 90.67 | 13.45 |
| Fixed search 400k | 63.50% | 39.00% | 22.83% | 103.79 | 14.14 |
| Equal prices, learn inverses 250k | 59.00% | 35.33% | 24.17% | 114.33 | 16.32 |

The 150k run saved 1.69% CPU and 0.82% elapsed
against 125k with the common delay. Changes in
solve rate by practice order were −0.17, +0.50
and 0.00 points. The difference on 4+ was +0.11
[−0.24, 0.50]. Differences use unrounded rates.
Intervals resample generating programs across
orders. Timing margins are separate.

**Learning functions still helps.** Against
prices alone at 175k, the 150k learner gains
1.83 points [0.47, 3.25], 2.44 [0.45, 4.63] on
4+, and reduces errors by 2.06 [0.73, 3.41].
The solve difference against handcrafted search
is +1.56 [−0.89, 4.03] and against equal prices
+6.06 [3.48, 8.76]. All controls received the
same scheduling change. The first limit covering
both medians also covers each practice order for
every control. All comparisons use refinement.

The grader replayed every submission. All records
agreed with the archive wherever the caps
overlapped. See `launch/tlegrid.py`,
`first-use-on-dev.log`, `tle-frozen.json`,
`tle-verified.json`, `audit-tle0.json`,
`audit-tle1.json`, `audit-tle2.json` and
`launch/plot-delaying-work-dev.py`. Locked
test unused. 2026-12-27 Pacific.

## Request-specific prices make more work avoidable

![The same delay saves more with prices that depend on the request](../reports/learning-value-20261221/when-prices-save-work.png)

**The delay saved 19.04% of executions with
request-dependent prices, 8.37% with manual
prices and 0.00% with global frequencies.** A
global estimate helped choose what to try but
provided no extra room to wait on this menu.
All comparisons keep the same learned functions.
Search decisions within each row are identical.

| Prices on training tune | Solved | 4+ | Executions saved | Solver CPU saved | Job CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|---:|
| Equal for basic operations | 67.70% | 53.10% | 0.00% | −1.41% | −1.42% | −0.73% |
| Handwritten | 68.38% | 51.33% | 8.37% | 9.28% | 5.91% | 5.18% |
| Learned frequencies | 70.10% | 56.64% | 0.00% | −1.44% | −1.43% | −2.50% |
| Learned per request | 72.16% | 61.95% | 19.04% | 21.68% | 14.65% | 10.82% |

For the last row, a delay increase of three to
five price units for at least one type, and no
greater increase for the other, accounts for
73.77% of original executions. These searches
saved 21.11% of executions. When neither type
could wait longer, execution counts agreed
exactly. For manual prices the delay increased
by one. Different policies also visit different
programs. This is evidence for exploiting the
structure of a learned policy, with no claim
about deliberately widening price differences.

Medians over fresh deployments at 100k, excluding
the common training cost. Practice and timing
have been charged together separately above.
See `launch/tlmgrid.py`, `scheduling-prices.log`,
`tlm-report.json` and `launch/plot-when-prices-save-work.py`.
2026-12-27 Pacific.

### Can the same schedule reduce the cost of verified learning?

Test transfer to a different kind of learner.
Here feedback from a verifier decides what becomes
a training label. The student learns from those
solutions once. It uses a handwritten backward
search, instead of discovering the backward rules.
Keep its [original training and deployment](#the-verified-pass-gets-cheaper-too)
at 100k and 400k.

* Repeat on excluded training sources with the
  ordinary schedule, refinement alone and refinement
  plus type delays. Rotate across repetitions.
  Check that each practice run, each newly fitted
  library and each 400k deployment agrees with the
  saved decisions. Replay all submissions and verify
  that fitting selects only correct first solutions.
  Measure median job cost across fresh processes on
  both clocks. Look for at least 5% additional
  savings on each over refinement alone.
* Find how far the combination stretches the
  original budget, also reporting coverage against
  refinement alone. Test 500k then 100k increments
  through 900k up to the first overrun of either
  original median. Freeze both limits before reading
  grades. Report consistency within repetitions and
  changes in incorrect submissions. 500k is known
  to lose slightly and 600k to gain little.
* For an accuracy comparison on dev require at
  least 0.20 points, a positive lower 95% bound
  overall and an increase on 4+ at a covered
  limit. An efficiency comparison at unchanged
  limits is useful independently if decisions
  agree and both savings clear 5%. No locked
  test. Prefix `tlv`. 2026-12-27 Pacific.

## Both scheduling changes pay for the verified learner

![Cost of the verified learner at the same and larger budgets](../reports/learning-value-20261221/verified-scheduling.png)

**Keep 400k.** At the same deployment limit the
full job cost fell by 17.34% CPU and 15.98%
elapsed on excluded training sources. Adding
type delays to refinement saved a further
6.24% and 5.60% relative to refinement alone.
Practice and fitting reproduced the earlier
decisions, definitions and prices. At 400k all
deployment answers, attempts and grades agree.

| Schedule and deployment | Solved | 4+ | Wrong | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|
| Original 400k | 77.30% | 64.04% | 18.07% | 403.91 | 66.16 |
| Refine 400k | 77.30% | 64.04% | 18.07% | 356.11 | 58.89 |
| Both 400k | 77.30% | 64.04% | 18.07% | 333.89 | 55.59 |
| Both 500k | 77.25% | 64.04% | 18.22% | 361.29 | 59.40 |
| Both 600k | 77.40% | 64.04% | 18.36% | 386.36 | 62.79 |
| Both 700k | 77.50% | 64.33% | 18.36% | 410.15 | 65.91 |

Against the original, practice alone saved
8.82% CPU and 6.58% elapsed. Deployment alone
saved 24.56% and 26.58%. The original full
budget covered 600k in every repetition. Going
to 700k exceeded CPU by 1.54%. The cheaper
refinement-only budget covered just 400k.

At 600k the overall gain of 0.10 points [−0.14,
0.34] is uncertain, 4+ is flat and errors rise
0.29 points [0.10, 0.54]. No reason to transfer
the larger limit to dev. See `launch/tlvgrid.py`,
`verification-and-delay.log`, `tlv-frozen.json`,
`tlv-report.json` and `launch/plot-verified-scheduling.py`.
2026-12-27 Pacific.

### Before checking the price of the original verified dev answers

Repeat the single verified 100k practice pass and
400k deployment on traced dev. Compare the original
lazy evaluator with backward refinement alone and
with both scheduling options. Use the same fixed
backward menu. Check for exact agreement on first
submissions, attempts and grades, and compare fitted
prices and definitions. Predict at least 5% job
savings on both clocks over refinement alone without
changing the answers. Use three rotated timing
repetitions and compare the medians, with coverage
in each repetition reported separately. Count all
practice, fitting, deployment and grading. Keep
independent replay and native compilation separate.

Keep the verified learner at 400k. Its predictions
are already known. This checks the cost of getting
those answers and whether the original comparisons
still hold with the same improvement on both sides.

Give the improved schedule to controls as well.
Fit prices alone to the same first solutions,
charging full practice to each learner. Also try
the fixed menu with its original prices and no
practice. Start at 400k. For prices alone take
100k steps to 800k. For fixed search include 600k
and 800k. Then use 1M, 1.25M, 1.5M, 2M, 2.5M,
3M, 4M as needed. Freeze the first cap covering
both medians and the first also covering all
timing repetitions before comparing solves.
Report overall, 4+ and wrong answers at covered
cost with 95% intervals paired by source. Predict
a positive lower bound against fixed search. The
earlier comparison against prices alone left a
gain uncertain. No change to the corrected
learner or long-budget comparisons. No locked
test. Prefix `tlu`. 2026-12-27 Pacific.

### Can the consumer itself decide when to finish its inputs?

Even the type-aware schedule finishes a full layer
of values at the beginning of a price level. Search
might stop before reaching the operation that can
use them. Test two refinements of lazy evaluation
in price-ordered dynamic programming.

* Keep a lower bound for each type as before,
  but wait until the **first operation** at that
  price that could consume the values. Preserve
  menu order. For binary operations the other
  input still costs at least the cheaper of a
  copy and a literal.
* Alternatively ask for the inputs when visiting
  an operation and an actual division of its
  budget between children. Skip empty pairs.
  Finish cheaper values of the same kind first
  to preserve deduplication order. In either
  version backward requests can still ask for
  pending values. Retain the original attempt
  boundary. Use fixed attempt limits only.
* Start with the ordinary request-only 25k learner
  in order zero at 10k and 100k on training tune.
  Keep learned backward steps, refinement, call
  caching and type delays. Compare to the public
  solver and an unchanged private build. Rotate
  over three fresh processes. Check answers,
  attempts and independent grades. Count retained
  intermediates and executions, and include policy
  evaluation in the clocks. Expect fewer executions
  for both but less overhead from the first.
* Require identical decisions and at least 5%
  lower solver CPU and 3% lower job CPU and
  elapsed medians at 100k against both references.
  Reject any 10k solver CPU regression above 3%.
  Only then check other orders and total cost
  with practice. No dev or test. Prefix `tma`.
  2026-12-27 Pacific.

## A finer schedule saves little over the price bound

**Keep the public delay.** Both alternatives
reproduced every decision, attempt total and
grade at 10k and 100k on tune. Neither reached
the 100k time targets. Each cell below is a
median saving versus the public implementation.

| Wait for | Limit | Executions | Solver CPU | Job CPU | Elapsed |
|---|---:|---:|---:|---:|---:|
| First operation | 10k | 1.52% | 2.55% | −0.87% | 0.68% |
| Operand request | 10k | 1.58% | 7.86% | 4.13% | 2.54% |
| First operation | 100k | 1.85% | 3.69% | 3.42% | 1.60% |
| Operand request | 100k | 2.00% | 4.29% | 2.41% | 1.21% |

Both reached 67.70% at 10k and 72.16% at
100k. Against the unchanged copy, 100k solver
CPU savings were 3.56% and 4.16%, elapsed
1.71% and 1.32%. Limiting completion to
actual operand requests cut retained values
by another 5.68% versus the public code but
saved few additional executions. No further
search. See `launch/tmavariant.py`, `launch/tmabuild.py`,
`launch/tmaentry.py`, `launch/tmagrid.py`,
`wait-for-an-operation.log` and `tma-report.json`.
2026-12-27 Pacific.

## The verified learner keeps 67.50% on dev at lower cost

![Scheduling savings with the same practice and dev answers](../reports/learning-value-20261221/verified-work-dev.png)

**Use both options.** Delaying work until an
operation can use it and answering backward
requests incrementally cut the whole job by
18.17% CPU and 15.41% elapsed. We recovered
the original programs, grades, attempts, prices
and definitions. Every timing repeat saved
on both clocks. The reduction against refinement
alone was 6.25% CPU and 4.53% elapsed. Elapsed
missed the 5% prediction.

| Method on traced dev | Solved | 4+ | Wrong | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|
| Original 400k | 67.50% | 43.67% | 22.33% | 229.96 | 34.82 |
| Refine 400k | 67.50% | 43.67% | 22.33% | 200.72 | 30.85 |
| Both 400k | **67.50%** | **43.67%** | **22.33%** | 188.17 | 29.45 |
| Prices alone 400k | 66.33% | 41.33% | 22.67% | 187.18 | 29.10 |
| Prices alone 500k | 66.50% | 41.67% | 23.00% | 207.04 | 31.81 |
| Fixed 1M | 63.83% | 39.67% | 24.33% | 209.79 | 27.55 |
| Fixed 1.25M | 64.17% | 40.00% | 24.67% | 271.16 | 35.45 |

Both control policies use both improvements.
The first limits covering both medians also
covered each repetition. Savings in practice
and fitting alone were 8.47% CPU and 6.07%
elapsed versus the original. In deployment
alone they were 24.02% and 23.78%.

* **Against fixed search at 1.25M**, +3.33
  points [1.17, 5.57] overall, +3.67 [0.00,
  7.64] at 4+ and −2.33 [−4.53, −0.16] wrong,
  with 30.61% less CPU and 16.93% less elapsed.
  The repetition with the largest fixed bill
  is unusually slow. The smallest savings among
  repetitions were 29.29% CPU and 15.68% elapsed.
* **Against learning prices alone at 500k**,
  +1.00 [−0.34, 2.45] overall, +2.00 [−0.34,
  4.62] at 4+ and −0.67 [−2.29, 0.96] wrong.
  The full learner saved 9.12% CPU and 7.41%
  elapsed. The extra solve gain is uncertain.
  Both learners paid for extracting the same
  verified answers. A price is a search cost
  assigned to an operation.

These are paired 95% intervals by generating
program. Dev answers for the primary solver
were known before this timing experiment.
See the [guide](../docs/GUIDE.md), `launch/tlugrid.py`,
`verified-first-use-dev.log`, `tlu-frozen.json`,
`tlu-verified.json` and `launch/plot-verified-work-dev.py`.
2026-12-27 Pacific.

### Recheck the short practice comparison with the same scheduler

Does the [short-budget result](traced-counterexample-teacher.md#reinvesting-practice-savings-on-traced-dev)
still fit when the corrected learner also uses
the faster public implementation? Time just the
original two recipes. Rebuild all fits and
compare with their original decisions. This
is a cost check on known answers with **no**
new deployment limits or accuracy selection.

* Compare a single verified 100k pass and 400k
  deployment against 50k, 100k and corrected
  100k practice with a 50k deployment. Keep
  all training stages and correction attempts,
  fitted prices and definitions. Enable type
  delays for all searches and backward refinement
  wherever there are joins. Keep native build
  and independent audits separate. Alternate
  recipe order over three fresh repetitions and
  charge each for its own practice and deployment.
* Predict the one-pass learner still costs
  less on both medians, retaining the original
  +2.50 points on dev. Compare each repetition,
  recompute the source-paired intervals for
  solves, 4+ and wrong, and report the ratio
  of paid practice savings to extra deployment
  cost on each clock. If the solve comparison
  no longer fits, say so. No extrapolation
  to a different deployment cap. No locked
  test. Prefix `tlw`. 2026-12-27 Pacific.

## One pass still wins the short job with the same scheduler

![Full job times and outcomes for both learners on dev](../reports/learning-value-20261221/same-scheduler-dev.png)

**For one short deployment use a single verified
pass.** Solve rate rose by 2.50 points [0.49,
4.66] with 7.69% less CPU and 25.36% less elapsed
than the corrected learner. On 4+ the improvement
was 4.33 points [1.37, 7.64]. These reproduce the
[original comparison](traced-counterexample-teacher.md#reinvesting-practice-savings-on-traced-dev)
with the new scheduling options on both sides.
Every fitted policy, practice decision, deployment
program, attempt total and grade agreed.

| Practice and deployment | Solved | 4+ | Wrong | No answer | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|---:|
| Corrected, 50k | 65.00% | 39.33% | 17.17% | 17.83% | 198.63 | 38.30 |
| One pass, 400k | 67.50% | 43.67% | 22.33% | 10.17% | 183.35 | 28.58 |

**This trade is for solve rate.** Wrong answers
rose by 5.17 points [2.60, 7.79], or 9.67 points
[5.32, 14.06] on 4+. When wrong answers carry a
penalty, see the [decision study](traced-agreement-across-searches.md#a-frozen-rule-avoids-errors-on-dev-at-a-cost-in-solves).
Intervals are paired by source. Each learner paid
for its own search, fitting, corrections and
grading. Savings ranged from 7.17% to 7.69% CPU
and 24.79% to 25.40% elapsed across repetitions.

| Time component | Corrected CPU s | One pass CPU s | Corrected elapsed s | One pass elapsed s |
|---|---:|---:|---:|---:|
| Practice with fitting | 173.23 | 81.74 | 34.71 | 14.99 |
| Deployment | 25.09 | 101.61 | 3.59 | 13.65 |

Each entry is a median. The medians of the jobs
can differ from sums of component medians. The
practice saving covers about **1.20 deployments**
of extra search on CPU and **1.96** on elapsed.
With these limits, even a second comparable
deployment would exceed the corrected learner's
CPU budget at the observed rates. Shorten the
search again or compare to longer practice before
reusing the fit. This is a projection. The
[longer indexed search](traced-counterexample-teacher.md#what-changes-with-a-long-deployment-budget)
is a different comparison.

See `launch/tlwgrid.py`, `same-scheduler-short-practice.log`,
`tlw-verified.json` and `launch/plot-same-scheduler-dev.py`.
2026-12-27 Pacific.
