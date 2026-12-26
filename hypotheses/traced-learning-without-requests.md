# Can a solver learn how to search before it sees a problem?

## Before generating values, 2026-12-21 Pacific

[Learning inverse programs](traced-synthesizing-inverses.md)
helps the solver work backward. The discovery method uses
the actual values that occur in earlier questions and
answers. A new machine may have no such history. Can we
obtain useful search behavior just by experimenting with
the operations available to the machine?

Start at the literal operations, which take no arguments.
Call any type-compatible function. Save the new values
and use them in further calls. Use the same solver to
answer questions about those experiences, such as how
to get back to one operand. The idea is related to
[novelty search](https://www.cs.swarthmore.edu/~meeden/DevelopmentalRobotics/lehman_ecj11.pdf)
and [learning inverse models through exploration](https://arxiv.org/abs/1301.4862).

* First remove **all training data**. Use the fixed lifted
  vocabulary. Give every non-read action the same price
  (round twice the natural log of vocabulary size). Use
  uniform prices for the reverse discovery search too.
  Do not count type signatures or the stack interpreter
  as learned. Do not read any traced data for this fit.
  No use of names or hardcoded forward solutions.
* Try a pool of unique values of each type. Choose operations
  uniformly with random argument tuples, sampling each
  operation equally in rounds. As a control use a pool
  weighted by encounter frequency. Try favoring the values
  responsible for *more* new discoveries, or a cap on the
  size of retained values, to limit wasted work. Start with
  8 and 32 calls per available operation per round, four
  rounds. Use the original learning code's signature
  grouping, collision check, disjoint pools and 80% rule
  validation, with up to 32 values per pool and 10k attempts
  per problem. Try one extra exploration round only if
  there are not enough teaching pairs. Use seeds 0, 1 and 2
  for a promising outcome, inspecting problems solved as
  well as unseen-argument recovery. Include learning costs
  and charge all exploratory work.
* Measure real cost and accuracy on traced tune at 10k
  and 50k. Save 10% for learned joins, with delayed
  evaluation, memoization and lifted operations throughout.
  Compare to entirely forward, handwritten joins, shuffling
  by signature, verified single-operation inverses and the
  same learner with pools from training questions. Expect
  at least two points over forward, positive change on
  4+ steps and a point over shuffling at a budget, with
  no more than a point lost to learning with data. Check
  forward with 25%, 50% and 100% more attempts, doubling
  further to cover both CPU and elapsed, including the
  one-time cost of discovery. Rotate close comparisons.
  Use held-out training groups, independent regrading and
  paired intervals by source for confirmation. A fit
  independent of the tasks may be reused across groups.
  Report the value of repeated use independently from
  first-use cost.
* Separately, measure whether a solver **with** prior
  experience can use this strategy when new actions are
  added, keeping its current student. Repeat inside the
  excluded training folds if within one point of
  discovery from training questions and answers. Do
  not adapt the discovery method to particular actions.
  No tuning on dev, training on tune or locked test.

Evidence and pilots in `checkpoints/learning-value-20261221/`.

## Training-free exploration on tune, 2026-12-25 Pacific

**The solver can learn to work backward before seeing a task.**
This test starts from equal operation prices. Input reads have
their usual fixed cost. The learner can inspect the machine,
including the existing lifted operations and types. The only
task-dependent input at deployment is the current request.

| Discovery or control | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Forward | 38.14% | 24.78% | 50.17% | 38.05% |
| Forward, twice the attempts | 42.61% | 29.20% | 52.23% | 39.82% |
| Handwritten joins | 56.36% | 40.71% | 62.89% | 50.44% |
| Values from training tasks | 56.36% | 38.94% | 61.51% | 46.02% |
| Uniform over distinct values | 56.36% | 38.94% | 61.51% | 46.02% |
| Same, single calls only | 56.36% | 38.94% | 61.51% | 46.02% |
| Same, procedures shuffled within type | 48.80% | 34.51% | 58.42% | 45.13% |
| Weight by encounter frequency | 56.36% | 38.94% | 61.51% | 46.02% |
| Weight by past progress | 55.67% | 38.94% | 61.51% | 46.90% |
| Distinct values of size at most 16 | 56.70% | 39.82% | 62.89% | 49.56% |

This is the first seed with eight draws per operation per round.
Increasing exploration fourfold gives 56.36% to 56.70% at 10k
and 61.51% to 62.54% at 50k. There is no clear benefit from
progress weighting. Discovery with the small values took 2.68 CPU
seconds and 0.90 elapsed seconds. Even the 2× forward run does
not cover both expenses after adding discovery. All returned
programs passed an independent check of their grades. See
`launch/{intrinsic.py,icheck.py,ieproof.py,planned-explore-ib.sh,planned-zero-training-ie.sh}`,
`ib-check.log`, `ie{10,50}-proof.json` and `audit-ie{10,50}.json`.

### Confirmation plan

Before the held-out runs, freeze uniform sampling of small values
with eight draws as the candidate and unrestricted distinct values
as a control. Keep the first seed as primary. Measure sensitivity
to independent discovery seeds. Use the source groups in
`folds.json` that never touched tune. For a fit that reads no
task data, charge discovery once, then sum deployment costs
over folds. For the task-informed comparison, fit from scratch
inside each training fold. Report paired 95% intervals by source.
Compare to longer forward search and signature shuffling, covering
CPU and elapsed with the first tested larger cap, including
discovery. Keep a separate deployment-only comparison. Also show
how far a learner with no experience is from handwritten joins
and from trained prices. No claim that the equal-price forward
solver is the strongest control.

**Simplification test.** Because single calls matched full discovery
on tune, try learning by directly testing each compatible action
on the teaching pairs, in price order. Keep the validation and
forward check on new requests. Charge every candidate execution.
A second control uses only literal input/output cycles, with no
search to undo binary actions. Predict the direct learner keeps
within one point of the full method and lowers discovery CPU by
at least 50%. Compare on tune first and confirm in excluded groups
under the same criteria. If it survives, prefer this simpler method
for a machine that has never seen requests.

## A solver can learn backward search before seeing a request

![Pre-task discovery and fixed-cost controls](../reports/learning-value-20261221/before-tasks.png)

**Small, self-generated values suffice.** At 50k the learner
solves 63.52% of excluded training problems. Learning on the
actual I/O of other training problems reaches 63.18%. This
comparison supplies the operations and their types and assigns
equal cost to all operations except reads. The discovery fit sees
no dataset, prior policy or action names as features. Selection of
the small-value exploration policy used tune.

| Attempts | Forward control | Control | Self-taught | Difference, points | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|---:|
| 10k | 40k | 50.51% | 56.31% | +5.80 [3.95, 7.64] | 24.50% | 14.79% |
| 50k | 200k | 57.72% | 63.52% | +5.80 [4.42, 7.21] | 18.85% | 16.14% |

Both comparisons charge exploration, discovery, loading, search
and grading. Doubling forward search did not cover both costs.
The next tested cap, quadrupling, did. Without discovery the
50k savings become 21.03% CPU and 21.58% elapsed. On 4+ steps
the 10k comparison is tied at 31.60%. At 50k it is 38.34% to
43.26%, +4.92 [2.26, 7.58]. Intervals are paired by source,
conditional on the learned rules. Times sum fresh jobs across
folds, with one shared task-independent fit. They do not include
an estimate of timing uncertainty.

* Independent discovery seeds give 56.31% at 10k and 63.47%
  to 63.61% at 50k. Removing the size limit gives 63.13% at
  50k, as does sampling by frequency. Weighting arguments by
  novelty they helped produce gives 62.69%. More elaborate
  curiosity did not help. With a full fit followed by removal
  of compound inverses the scores are 56.31% and 63.47%.
* The shuffle control keeps 29.41% of assignments in place,
  including useful rules. At equal attempts it loses 1.85
  points at 10k and 1.12 at 50k. Giving it 25% more attempts
  yields differences of +0.24 [−0.64, 1.12] and +0.68
  [0.05, 1.33] in favor of discovery. The matching pairing
  is useful, but having a menu of candidate inverse programs
  already explains much of the gain over forward search.
* Handwritten joins with equal prices give 54.16% and 62.93%.
  At 50k the difference is uncertain, +0.58 [−0.29, 1.44].
  With the original hand-set word prices and joins they solve
  **67.17%** and are cheaper. The self-taught solver spends
  68.38% more CPU and 67.67% more elapsed time there.
  A [trained policy with learned functions](traced-synthesizing-inverses.md#does-the-learner-need-the-extra-inverse-operations)
  is stronger still.

The whole learner is in the private pilot `launch/intrinsic.py`
and the [ordinary inverse learner](../experiments/traced_fragments/inverses.py).
See `launch/{generalize-ig.sh,intrinsic-groups-ji.sh,jpool.py,plot-before-tasks.py}`,
`ic-check.log`, `ji-paid.json`, `audit-ji?b{10,50}.json` and
`ji?b{10,50}-*.monotonic.json`. Independent grading agrees on
100%. No late, missing or duplicate rows entered the readout.

### How simple can discovery be?

On tune, direct testing of one compatible operation at a time
reduced discovery from 2.68 to 0.59 CPU seconds and from 0.90
to 0.62 elapsed seconds. Its 54.30% and 61.51% miss the
one-point target. Allowing only unary cycles gives 42.61% and
50.86%. The direct version treats both inputs as mandatory
whenever given the goal and one known argument. Search often
uses just the goal. For example, a projection from a pair
can ignore the other member. See `launch/{directdisc.py,direct-je.sh}`,
`jd-check.log` and `je{10,50}-proof.json`.

Before extending the learner, add every arrangement of input
reads to single-operation discovery. Permit unused and repeated
arguments but require reading the goal. Keep the same validation
and complexity test. Predict it recovers the one-point margin
and retains half the CPU savings or more. Give handwritten
joins and shuffling extra attempts for covered comparisons.
Recheck close timings in rotated order.

With an experienced solver on tune, exploration yielded 71.82%
and 74.57% vs 71.82% and 74.91% for mining training values.
Handwritten joins reached 71.48% and 73.88%. This passes
the threshold for per-fold refitting. See `id-check.log` and
`ig{10,50}-proof.json`.

## A single operation suffices for most of the gain, 2026-12-25 Pacific

[![Cost and solve rates](../reports/learning-value-20261221/one-operation.png)](../reports/learning-value-20261221/one-operation.png)

**Use the simpler method.** Choose how to read the inputs and
test one operation to recover a missing argument. For example,
a goal can be used twice or the supplied partner can be ignored.
On tune, this gives 56.70% at 10k and 62.54% at 50k. Learning
takes 0.70 CPU seconds and 0.74 elapsed instead of 2.68 and 0.90.

On held-out training groups, all rows below use equal forward
prices. Include discovery once and sum whole jobs across groups,
taking median costs within a repeated cell. At 50k and above,
4+ denotes the longer reference programs. Intervals are paired
by source.

| Control | Control solved | One operation | Gain in points, 95% | Total CPU | Elapsed |
|---|---:|---:|---:|---:|---:|
| Forward 40k vs 10k | 50.51% | 56.31% | +5.80 [3.95, 7.64] | −26.99% | −16.99% |
| Forward 200k vs 50k | 57.72% | 63.47% | +5.75 [4.36, 7.16] | −21.09% | −17.08% |
| Shuffle 62.5k vs 50k | 58.99% | 63.47% | +4.48 [3.40, 5.59] | −11.14% | −9.81% |
| Full discovery 50k | 63.52% | 63.47% | −0.05 [−0.15, 0.00] | −2.67% | −1.25% |
| Learn on prior values 50k | 63.18% | 63.47% | +0.29 [0.00, 0.60] | −6.65% | −12.30% |
| Handwritten joins 50k | 62.93% | 63.47% | +0.54 [−0.34, 1.39] | −5.26% | −0.44% |

The 4+ comparison against forward at 200k improves from 38.34%
to 43.12%, +4.78 points [2.13, 7.43]. At 40k against 10k both
reach 31.60%. The simpler learner gives 63.47% to 63.57% at
50k across exploration seeds. Full discovery gives 63.47% to
63.61%, while shuffling those full rules gives 55.58% to
62.40%. A lucky shuffle can preserve useful correspondences.
Handwritten joins **and** hand-set prices remain better at
67.17% and cheaper on both clocks.

### Adding rules to a solver that already learned prices and functions

Use the existing corrected student in each excluded fold. Full
discovery on generated values and discovery on prior requests
agree on 99.95% of grades at each budget. Each learner pays for
its own rule discovery. The underlying frozen policy is common.

| Attempt cap | Handwritten joins | From prior requests | Self-generated | Self-generated vs hand in points, 95% |
|---|---:|---:|---:|---:|
| 10k | 71.94% | 72.63% | 72.67% | +0.73 [0.10, 1.37] |
| 50k | 75.69% | 75.60% | 75.65% | −0.05 [−0.50, 0.40] |

Compared with handwritten joins, self-generated rules cost
26.46% more CPU and 61.90% more elapsed at 10k, 15.78% and
37.96% more at 50k. Even doubling the handwritten budget fell
0.25% short on elapsed at the larger cap, with 76.38% solved.
Shuffled rules at 62.5k are worse at 74.38%, with both costs
covered. This is evidence for replacing access to past examples
during discovery. There is no efficiency win over the existing
handwritten joins here.

Independent grading and repeat checks passed. Some timings
recorded a dirty tree during unrelated figure and report edits.
The timed solver and VM digests matched. See
`launch/{projectdisc.py,project-jg.sh,intrinsic-groups-jk.sh,intrinsic-groups-jl.sh,jpool.py,plot-one-operation.py}`,
`jp-check.log`, `jg{10,50}-proof.json`, `jp?-project.json`,
`js?0-small8.json`, `audit-j{k,l}?b{10,50}.json` and
`{jk-paid,jl-paid,jl-full}.json`.

## Before learning prices from requests, 2026-12-25 Pacific

Machine exploration learns a backward question. The
[reconstruction result](traced-learning-prices-without-requests.md)
suggests learning demand from real problems instead. Combine the
simple rules with [online prices and function discovery](streaming-function-discovery.md).
Start every non-read operation at equal price. Give the learner
the **submitted path**, including mistaken fits. No grade,
counterexample, source label or answer archive enters learning.

* Freeze the seed 0 menu learned with one operation, including
  permutations and repeated reads. Training uses the mining
  stream, 50k attempts, ridge with doubling and a final update,
  capacity 1536 and up to 96 new functions. Keep ordinary
  features, delayed evaluation, call caching, lifted vocabulary
  and a 10% join reserve. Measure first answers online, then
  test the frozen price model on tune at 10k and 50k. Exclude
  list decomposition first. Use identical stream order, seed 0.
* Compare forward only, the fixed menu, within-signature
  shuffling, and handwritten joins. Keep learned inverse
  bodies fixed when forward prices change. Also evaluate a
  learner without growth, and a frozen equal-price control.
  For a close result check crossing training-time and final
  rules, a full search for inverses, or using the price learner
  from the handwritten stream. Compare unchanged manual prices
  and joins. Debit exploration, path updates, search, output
  verification and loading. Show deployment costs separately.
* Predict that the simple learner gets within one point of
  handwritten joins on first encounters and beats forward and
  shuffled search by a point at 50k online or on tune, improving
  4+ as well. Before dev require a paired 95% interval above
  zero by source on training groups for an improvement over
  a learner without joins or with shuffled rules. Compare
  controls at equal attempts then 25%, 50%, 100% more and
  double further to cover CPU and elapsed. Check additional
  stream orders 1 and 2 on a promising result, also tracking
  the simpler price-only learner and the original fixed prices.
  Use the existing split throughout. No dev selection or
  locked test. Register the dev decision separately.

### Order zero, first submissions and frozen transfer

The [integrated command](../experiments/traced_fragments/explore.py)
reproduced the simple rules in order for each exploration seed.
The first learner starts from equal prices. It has no records
of solutions when it first runs. It learns prices and functions
from each previous batch of **ungraded** submitted programs.

| Search | Online 50k | Online 4+ | Frozen tune 50k | Frozen tune 4+ |
|---|---:|---:|---:|---:|
| Forward only | 64.49% | 44.52% | 68.38% | 56.64% |
| Shuffled inverses | 67.51% | 49.86% | 71.13% | 61.06% |
| Handwritten joins | 71.21% | 54.78% | 70.45% | 57.52% |
| Self-taught joins | **71.41%** | **56.18%** | **72.51%** | **64.60%** |
| Self-taught joins, prices only | 71.16% | 55.34% | 68.73% | 55.75% |
| Self-taught joins, no online updates | 63.47% | 43.12% | 62.54% | 48.67% |
| Fixed prices and manual joins | 67.17% | 46.77% | 66.67% | 49.56% |

The self-taught learner gains 7.94 points [6.36, 9.53] online
against the same rules with frozen equal prices. It uses 9.35%
less CPU and 1.03% less elapsed including discovery. Against
forward-only learning it gains 6.92 points [5.57, 8.31] but
uses 21.58% more CPU and 12.37% more elapsed. The online
increment over handwritten joins is uncertain at +0.19 points
[−0.84, 1.23]. The price-only learner is also close. These
are **equal attempts**, conditional on stream order. Continue
with the registered extra budgets and stream orders before dev.

Grade replay matched. The rollout used a dirty checkout at
`27a6aee` with the pending integration in `39de093`. VM and
search source digests matched across comparisons. See
`launch/{from-own-search-zm0.sh,zmpool.py}`,
`explore-{0,1,2}.json`, `zm0-summary.json`,
`zm0-*.npz`, `audit-zm0.json` and `audit-zm0t{10,50}.json`.

## Before frozen dev transfer, 2026-12-25 Pacific

Averaging the registered stream orders, learning prices, calls
and backward steps from scratch reaches **71.86%** on first
encounters vs 64.49% for learning without backward steps.
The difference is +7.37 points [6.29, 8.49]. Shuffling the
rules gives 67.95%, a drop of 3.91 [3.07, 4.79]. Removing
function discovery gives 71.00%, a drop of 0.86 [0.27, 1.46].
Handwritten joins yield 71.28%, within the interval for a tie.
On tune at 50k the frozen learner scores 72.16%, vs 69.87%
without new functions, 70.56% for handwritten joins. At
10k it scores 68.38%, vs 67.01% and 68.16%. See
`zmb-confirm.json`. These equal-attempt results clear the
transfer gate. They do not establish cost coverage.

**Freeze the method.** Use the trained models from each
50k mining stream in orders 0, 1 and 2. Keep the seed 0
one-operation inverse file fixed throughout. Compare the integrated
discovery command with the pilot on rule identity and order. Report
differences in code and metadata separately. No fitting
or method choices on dev. Do not open the locked test.

* Evaluate at 1M on traced dev. Keep the lifted language,
  uniform initial prices, delayed evaluation, call memoization
  and the existing indexed fallback for list outputs. Within
  an order use each method's own final stream estimate and
  vocabulary. The learner obtains only the submitted search
  path, even if it is wrong. Independently grade all returned
  programs. Count ordinary grading in the job, audit separately.
  Use the same warmed native build throughout.
* **Primary.** Compare with the stream learner using forward
  search only during learning and deployment. Also compare to
  learning prices without adding functions, holding the
  discovered backward rules fixed. Predict an improvement at
  covered total cost on both, with stronger evidence against
  forward search. Require a positive 95% paired interval by
  source with positive change at 4+ for a solve claim. Report
  effects by order and outside the existing training-program
  replay set. Keep the same source together across stream
  orders. Intervals are conditional on these orders.
* Report handwritten joins throughout the stream, and fixed
  manual prices with handwritten joins, as distinct controls.
  Check whether the benefit of learning the rules over shuffling
  survives long searches. Include the prior verified student
  with counterexample feedback as an external reference with its
  own training bill. Separately test the integrated full learner
  from [prior task values](traced-synthesizing-inverses.md) with
  this corrected student, at 1M versus handwritten joins and
  forward search. No mixing of this teacher's labels with the ungraded
  learner. Predict a gain over forward search and little
  separation from handwritten joins.
* Give each control the same 1M budget first, then 1.25M,
  1.5M, 2M, 3M and double further as required to cover both
  median total CPU and monotonic elapsed. Keep training unchanged.
  Charge a full training stream and one discovery to a single
  deployment, where applicable. The graded reference reuses
  [the earlier training measurements](traced-selective-reuse.md#learning-with-a-common-cache-training-included).
  Report search-only costs separately. Rotate the order of
  runs. Repeat close timing comparisons on a quiet machine
  before relying on a small lead. Choose additional budgets
  by cost only. No model changes as a result of these scores.

Private run names start with `zd` under the checkpoint directory above.

## Online comparisons including discovery, 2026-12-25 Pacific

[![Online accuracy at covered cost](../reports/learning-value-20261221/ungraded-steps.png)](../reports/learning-value-20261221/ungraded-steps.png)

**The solver can learn both directions of search from its own
experience.** It teaches itself the backward steps by exploring
its action set. On real requests the same learner uses its
previous submissions, including errors, to price forward steps
and build functions. No grade enters the update. The first
answers count. An always-forward learner given four times as
many attempts solves **69.28%**, compared with **71.86%** for
the learner, which saves 34.36% CPU and 20.55% elapsed. The 4+ scores are 51.54% and 55.57%,
+4.03 points [2.10, 6.01].

| Control | Control solved | Gain at 50k in points, 95% | CPU | Elapsed |
|---|---:|---:|---:|---:|
| Equal prices with the same rules, 50k | 63.47% | +8.39 [7.05, 9.80] | −9.08% | −0.89% |
| Forward learner, 100k | 66.98% | +4.89 [3.91, 5.89] | −5.37% | +2.43% |
| Forward learner, 200k | 69.28% | +2.58 [1.64, 3.53] | −34.36% | −20.55% |
| Shuffled rules, 62.5k | 68.73% | +3.13 [2.33, 3.98] | −6.17% | −3.67% |
| Fixed manual solver, 200k | 71.26% | +0.60 [−0.72, 1.90] | −30.25% | −14.41% |
| Prices only with the same rules, 62.5k | 71.64% | +0.23 [−0.39, 0.86] | −6.44% | −2.25% |
| Learned prices and functions, manual joins, 62.5k | 72.06% | −0.19 [−0.82, 0.41] | −5.01% | +1.15% |

The 50k learner is close to manual joins. With 25% more attempts
the manual joins have a small numerical lead and still fall
slightly short on elapsed. Giving them 50% more on order zero
already produced 72.67% and covered both clocks. The [completed 75k result](#the-rules-help-when-solving-the-new-question-2026-12-25-pacific)
covers both clocks across orders. There is no evidence here
that the learned mechanism is better than the manual one.
The price-only comparison is also sensitive to a small change
in clocks. At 50k, new functions add 0.86 points but save just
1.09% CPU and 0.34% elapsed. With more work that lead narrows.
Do not claim a speed gain from these small cost differences.

Use medians of total CPU and monotonic elapsed, including
loading, grading, online updates and one discovery when needed.
For the nonlearning arms use order zero where no other orders
were run. The 62.5k and 75k forward and manual fixed trials
were screened on order zero before extending the higher caps.
Each request and all its presentations across orders stay
together for resampling by source. These are intervals for
the recorded streams, conditional on their orders. The learner
would take different paths on a new stream. Independent replay
agreed. The first order includes the integration checkout
described above. Some timing runs overlapped small analyses
on separate logical cores. Repeat close timing cells if a
recommendation would depend on them.

See `launch/{from-own-search-zm0.sh,from-own-search-zmx0.sh,from-own-search-zmy0.sh,own-search-orders.sh,zmbatch.py,plot-ungraded-steps.py}`,
`zmb-paid.json`, `audit-zm{0,1,2}.json`,
`audit-zmx{0,1,2}.json`, `audit-zmy0.json`,
`zm?-*.monotonic.json` and `zmx?-*.monotonic.json`.

## Timing decision after the first round, 2026-12-25 Pacific

Before extending the attempt budgets, the first 1M median
for the self-taught learner exceeds forward search by
31.09% CPU and 27.06% elapsed. It exceeds fixed manual
search by 90.28% and 133.26%. The learner with no new
functions was cheaper by roughly 1% on each clock.
Give these methods 1.25M next. The median elapsed gap to
shuffled rules is only 0.03%, and to handwritten rules
1.41%. The first regrades are complete. At this cap the
ungraded learner scores 67.17%, vs 62.89% with forward-only
learning, 64.11% shuffled, 68.11% handwritten, 66.44% with
no new functions and 65.33% with fixed manual prices.
See `zd-summary.json`. The corrected student comparison
is running separately.

**Guard against clock noise.** Keep the first median that
covers both for each comparison. Whenever the smaller of
the two cost margins is within 5% of parity at the boundary,
also report the next rung if that could change the solve
conclusion. Repeat the timing of a close comparison before
claiming an efficiency gain that depends on it. Rotate orders,
record the original comparisons, require agreement of programs
on repeats, and report disagreements in cost coverage rather
than silently picking a faster run. A solve difference that
persists on either side of the cost threshold is preferable
to drawing a conclusion from a 1% difference in time.

## Does backward search teach a better forward policy?

**Before crossing the models and the search, 2026-12-25 Pacific.**
Improving an online solver can also change what it teaches
itself. With self-taught joins the 50k stream gains 7.37 points
on first submissions. The share of all requests that yield an
incorrect fit **also rises**, from 13.46% to 17.89%. Do the
extra answers make the learned action prices more useful for
future requests? This is a training-only follow-up to the
registered comparison. No further dev selection.

* Cross the final predictors from the already trained streams
  in orders 0, 1 and 2 with search at deployment. Use the
  same initial uniform pricing, lifted vocabulary, learned calls,
  lazy evaluation and call cache. Switch only the availability
  of reverse steps at deployment. Use forward only or 10%
  self-generated joins. Compare models from training with
  these two search modes. Include training with handwritten
  and shuffled rules as controls. Keep models frozen. Do not
  relearn the inverse menu or reuse one model's calls in another.
* First compare predictions for a common set of **verified**
  programs from the earlier corrected policy on tune at 50k
  (handwritten joins, `ea50-hand`). Inline learned functions
  to express every path in the same base operations. Ignore
  reads, use a common normalization over the original vocabulary
  and check relative action likelihood and top-8 recall. Also
  compare training on each stream with using just its marginal
  frequencies. This diagnostic conditions on past successes and
  on the teacher's choices. Never fit to these programs.
* Predict some benefit from better labels on longer programs,
  but a larger benefit from the backward computation itself.
  Check both at 10k and 50k on tune with independent grading.
  Report the effect of the training policy holding deployment
  fixed, the reverse comparison, and the interaction. Group each
  source across orders for paired uncertainty. If a cheaper
  training policy matches or beats a more expensive one at
  both caps within half a point, consider using the expensive
  search only at deployment. Require a point improvement with
  positive 4+ and no loss beyond half a point at the other cap
  or a 10% reduction in total CPU and elapsed at matched score
  before scaling up. For a new solve claim first confirm on
  excluded training groups and give the cheaper method 25%,
  50%, 100% more work then double further to cover both costs.
  Charge discovery once if used at any point.

### Predicting the same accepted paths

The most likely actions change substantially with the question.
They change little in aggregate with the solver that produced
the training data. Among verified tune paths from the earlier
corrected policy with handwritten joins, conditional prices
cover 69.33% of actions with their eight highest predictions
after self-taught training. Marginal frequencies cover 38.17%.
For forward training the comparison is 69.67% vs 37.89%.

| Search while collecting submissions | Top-8 recall | Recall on 4+ | Relative action likelihood vs forward |
|---|---:|---:|---:|
| Forward | 69.67% | 64.23% | reference |
| Self-taught joins | 69.33% | 62.95% | +6.02% [−3.31%, +19.30%] |
| Handwritten joins | 69.28% | 63.23% | +7.98% [−2.96%, +23.74%] |
| Shuffled joins | 70.11% | 64.66% | +11.50% [+1.20%, +25.78%] |

The self-taught minus forward difference in recall is −0.34
points [−2.19, +1.64]. Use the same base operations for every
model. Normalize over them before rounding and weight each
operation occurrence equally. Geometric likelihood ratios
average log differences across orders. Resample source groups
with all their orders together. The wide intervals warrant a
[check for extreme predictions](traced-uncertain-predictions.md).
This comparison covers only the teacher's verified answers.
A separate test measures the effect on solving.
See `launch/crosspredict.py`, `cross-predict.json`,
`audit-ea50.json` and `ea50-hand.rows.jsonl`.

## Frozen dev transfer with training charged, 2026-12-25 Pacific

![Paired dev changes](../reports/learning-value-20261221/backward-dev.png)

**Backward steps improve on longer forward search in both
learning regimes.** The learner starting from equal prices
and using its own submissions reaches **67.17%** vs 64.17%.
With the earlier corrected student, learned joins give **69.33%**
vs 65.67%. In both cases forward search gets twice the
deployment attempts and spends more CPU and elapsed time after
paying for training. Neither learned menu establishes a gain
over handwritten joins. The best of these point estimates
remains 69.50% for the corrected student with handwritten joins.
The interval against the fixed manual solver also includes zero.

### What the solver can learn without grades

The solver created its backward rules before seeing any tasks.
During a training stream it learned prices and callable functions
from the first program it submitted for each request with a fit.
No grade, repaired answer or hidden pair entered the learner.
The evaluator still graded submissions. Freeze each final
model and average the dev solve rates across the registered
orders. The self-taught model at 1M gets **67.17%** overall,
**43.89%** on 4+ steps and **57.45%** outside direct replay.

| Control and attempt cap | Solved | 4+ | Outside replay | Learner gain and 95% interval in points | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Forward only at 2M | 64.17% | 38.78% | 53.18% | +3.00 [1.06, 5.06] | −19.02% | −14.88% |
| Shuffled rules at 1M | 64.11% | 38.56% | 53.41% | +3.06 [1.41, 4.84] | −0.96% | −0.03% |
| Prices only at 1.25M | 66.89% | 44.00% | 57.30% | +0.28 [−1.01, 1.57] | −14.17% | −10.80% |
| Fixed manual solver at 3M | 66.00% | 42.33% | 56.63% | +1.17 [−0.82, 3.20] | −35.75% | −20.58% |
| Handwritten joins at 1M | 68.11% | 44.89% | 58.50% | −0.94 [−2.05, 0.11] | −3.77% | −1.41% |

* **Search direction.** The gains over forward-only learning
  are +2.67, +3.33 and +3.00 points by order. The effect is
  +5.11 [1.53, 9.06] on 4+ and +4.27 [1.70, 7.08] outside
  direct replay. At the nearly equal-cost 1.5M comparison the
  gain is +3.72 [1.80, 5.83]. At that cap the learner uses
  0.73% more CPU and 2.95% more elapsed.
* **Rule content.** The 1M shuffle matched elapsed to within
  0.03%. Even giving that control 1.25M yields 64.44% and
  39.00% at 4+. The learner gains +2.72 [1.09, 4.50] overall
  with 15.33% less CPU and 12.61% less elapsed. The useful
  association between an operation and a way of reversing it
  matters beyond just making extra guesses.
* **New functions.** Prices alone retain the same learned
  backward rules. At 1M the gain from adding functions is
  +0.72 [−0.51, 1.95]. At the covered comparison 4+ moves
  by −0.11 points. The positive online result on first
  encounters did not yield clear evidence on dev.
* **What changed.** After the fact, transitions between no answer
  and a right answer account for a net +4.44 points vs the
  covered forward solver. Switching between wrong and right
  answers costs 1.44 points. Wrong submissions rise from
  15.33% to 24.56% of all requests. Finding a fit and choosing
  one that extrapolates are different problems.

### Holding the corrected student fixed

The same [verified student](traced-counterexample-teacher.md)
and its vocabulary are used throughout this comparison.
Only backward search at deployment changes. Inverses came
from training values and the same learned price model.
At 1M learned joins reach **69.33%**, **46.00%** at 4+
and **59.78%** outside direct replay.

| Control and attempt cap | Solved | 4+ | Outside replay | Learner gain and 95% interval in points | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Forward only at 2M | 65.67% | 40.00% | 54.83% | +3.67 [2.14, 5.36] | −15.38% | −11.92% |
| Handwritten joins at 1M | 69.50% | 46.33% | 60.00% | −0.17 [−0.53, 0.00] | −1.94% | −0.05% |

The gain over forward is +6.00 [3.25, 9.19] at 4+ and
+4.94 [2.92, 7.29] outside replay. The full +3.67 overall
comes from recovering misses, net of any losses. At 1.5M
the control reaches 65.33%, a gap of 4.00 [2.41, 5.74].
Its CPU cost exceeds the learner's and its elapsed time
falls short by about 0.4%. Neither conclusion depends on
those small differences. The [first round](traced-synthesizing-inverses.md#first-dev-budgets-2026-12-25-pacific)
also checked that the earlier student's programs reproduce.

The 69.50% reference is 2.33 points above the 67.17% ungraded
learner at 1M [0.55, 4.18], with higher costs. This is an
external reference. Training data, supervision, library and
search rules all differ. The difference alone cannot measure
the value of grading.

### Paying for a deployment

For each comparison take the first registered control cap that
covers both median CPU and median elapsed time. Each measurement
includes a complete training pass or the full multipass student
bill, one discovery when applicable, and a separate process
for evaluation with model loading and a warm native build. This
includes ordinary grading. Audit replay is separate. The
fixed manual solver uses the original prices and handwritten
joins. Its training bill is zero.

| Ungraded comparison | Solved | Deployment CPU s | Elapsed s | Total CPU s | Total elapsed s |
|---|---:|---:|---:|---:|---:|
| Self-taught at 1M | 67.17% | 335.98 | 43.51 | 434.33 | 68.25 |
| Forward only at 1M | 62.89% | 251.64 | 32.28 | 331.32 | 53.71 |
| Forward only at 1.25M | 63.06% | 301.64 | 38.91 | 381.32 | 60.33 |
| Forward only at 1.5M | 63.44% | 351.52 | 44.87 | 431.20 | 66.29 |
| Forward only at 2M | 64.17% | 456.66 | 58.39 | 536.34 | 80.18 |
| Shuffled rules at 1M | 64.11% | 342.97 | 44.05 | 438.56 | 68.27 |
| Shuffled rules at 1.25M | 64.44% | 418.96 | 54.00 | 513.00 | 78.10 |
| Prices only at 1M | 66.44% | 332.50 | 42.58 | 429.78 | 67.44 |
| Prices only at 1.25M | 66.89% | 410.43 | 52.54 | 506.04 | 76.51 |
| Handwritten joins at 1M | 68.11% | 350.05 | 44.86 | 451.36 | 69.23 |
| Fixed manual solver at 1M | 65.33% | 228.26 | 29.26 | 228.26 | 29.26 |
| Fixed manual solver at 1.25M | 65.50% | 296.68 | 37.89 | 296.68 | 37.89 |
| Fixed manual solver at 1.5M | 65.50% | 343.76 | 43.96 | 343.76 | 43.96 |
| Fixed manual solver at 2M | 65.33% | 446.38 | 57.01 | 446.38 | 57.01 |
| Fixed manual solver at 3M | 66.00% | 675.96 | 85.93 | 675.96 | 85.93 |

| Corrected student | Solved | Deployment CPU s | Elapsed s | Total CPU s | Total elapsed s |
|---|---:|---:|---:|---:|---:|
| Learned joins at 1M | 69.33% | 291.43 | 37.88 | 540.01 | 91.83 |
| Forward only at 1M | 64.00% | 208.45 | 26.83 | 453.42 | 79.52 |
| Forward only at 1.25M | 64.83% | 251.54 | 32.74 | 496.51 | 85.46 |
| Forward only at 1.5M | 65.33% | 298.74 | 38.76 | 543.59 | 91.45 |
| Forward only at 2M | 65.67% | 392.53 | 50.92 | 638.19 | 104.26 |
| Handwritten joins at 1M | 69.50% | 306.66 | 39.46 | 550.68 | 91.87 |

Take the median **after** summing charges within each order.
Use the [earlier training measurements](traced-selective-reuse.md#learning-with-a-common-cache-training-included)
for the corrected student. The discovery jobs cost 0.69 CPU
and 0.72 elapsed seconds with self-generated examples, 3.62 and
1.28 with training values. The shuffled control is charged
the same discovery cost as the real rules. The solver calls
alone use 324.37 CPU seconds vs 447.84 forward for the
ungraded comparison and 280.49 vs 384.44 for the corrected
student, excluding loading and grading.

All solvers used the lifted vocabulary, delayed evaluation,
call caching and the same indexed fallback for lists. A 10%
reserve is used when backward steps are enabled. The attempt
cap covers the whole task. Intervals resample generating
programs, keeping all orders together. They condition on the
trained models. Outside replay removes tasks solved by a
whole program from the earlier archive. A program missing
there may be in a different archive.

The integrated discovery reproduced the pilot's roles, rules
and order. Every reported program was independently regraded
with full agreement. Each deterministic control reproduced its
return and work across rotations. Some jobs record documentation
edits as a dirty checkout. The solver and VM digests agree.
Light analyses ran on separate logical cores during parts of
the comparison. Interpret the time gaps below 5% as uncertain.
The longer forward controls and shuffle sensitivity comparison
avoid relying on close timings. No locked test access.

### Reproduction and evidence

[Commands](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)
include the stream, frozen model and independent audit.
In the checkpoint directory above see
`launch/dev-self-{zd,ze,zf,zg,zh,zi}.sh`,
`launch/{zdcost.py,zdpay.py,zdmoves.py,plot-backward-dev.py}`,
`zi-summary.json`, `zi-moves.json`, `zdx.json`, `iut.json`,
`mb-final.json`, `ad-groups.json`, `audit-mt.json`,
`audit-z[d-i][012].json` and `z[d-i][012]-*.monotonic.json`.
The source records link the inputs by digest.

## The rules help when solving the new question, 2026-12-25 Pacific

![Separating training and search](../reports/learning-value-20261221/when-to-use.png)

**Using backward steps at deployment adds 4.01 to 6.53 points
on tune.** The original forward policy benefits immediately.
Using those steps also during training gives no clear improvement
in subsequent predictions or solves. This is compatible with
the large effect on first encounters. When answers matter during
learning, the backward steps are useful then too.

| How the solver learned | 10k forward | 10k with discovered rules | 50k forward | 50k with discovered rules |
|---|---:|---:|---:|---:|
| Forward search | 61.63% | 68.16% | 68.16% | 72.74% |
| Discovered rules | 62.20% | 68.38% | 68.16% | 72.16% |
| Handwritten joins | 61.51% | 68.38% | 67.93% | 70.90% |
| Shuffled rules | 61.40% | 67.93% | 69.53% | 72.28% |

* Given a model trained with forward search, the gains from
  using discovered rules are +6.53 points [3.86, 9.40] at
  10k and +4.58 [2.46, 6.90] at 50k. On 4+ steps the gains
  are +5.60 and +6.78. Equal attempt comparisons. For
  [cost coverage on dev](#frozen-dev-transfer-with-training-charged-2026-12-25-pacific)
  the two policies there trained with their respective search.
* When both deploy the rules, the training effect is
  +0.23 [−1.28, 1.84] at 10k and −0.57 [−2.21, 1.22]
  at 50k. The interaction, the change in the deployment effect
  when also training with the rules, is −0.34 [−2.23, 1.47]
  and −0.57 [−1.97, 0.74]. Intervals are paired 95% by source,
  keeping the orders together.
* Deploying learned rules after forward training reduces
  the cost relative to using them throughout. With discovery,
  training, grading and the tune pass included, the saving
  is 16.39% CPU and 9.05% elapsed at 10k, 15.45% and
  8.72% at 50k. The elapsed savings fall short of 10%.
  Retain forward training as a cheaper control for
  [learning from corrections](traced-learning-from-corrections.md).
  No new dev comparison for this change alone.

**Completing the online cost comparison.** At 75k, the first
handwritten control covering both clocks, online accuracy
is 72.48% vs 71.86% with self-generated rules at 50k. The
learner changes accuracy by −0.62 points [−1.26, 0.00],
using 19.27% less CPU and 9.22% less elapsed. At 4+ steps
the change is −0.98 [−2.16, 0.23]. This completes the
[online comparison](#online-comparisons-including-discovery-2026-12-25-pacific).
The extra work for the handwritten control matters.

All returned programs agree with independent grading. Using
the same method at both stages reproduced the earlier programs
and attempts. See `launch/{cross-solver-xc.sh,xcstudy.py,plot-when-to-use.py,zmbatch.py}`,
`launch/from-own-search-zmy{0,1,2}.sh`, `xc-paid.json`,
`zmb-complete.json`, `audit-xc?t{10,50}.json` and
`audit-zmy?.json`.
