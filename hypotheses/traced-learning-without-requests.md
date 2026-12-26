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
