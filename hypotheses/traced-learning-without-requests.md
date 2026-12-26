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
